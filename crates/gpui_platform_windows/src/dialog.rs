use std::{
    cell::RefCell,
    ffi::OsString,
    os::windows::ffi::{OsStrExt as _, OsStringExt as _},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as _, Result, anyhow};
use futures::{
    channel::oneshot,
    future::{Either, select},
    lock::Mutex,
};
use gpui::{ForegroundExecutor, PathPromptOptions, PromptButton, PromptLevel};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::*,
        System::{Com::*, Threading::GetCurrentThreadId},
        UI::{
            Controls::{
                TASKDIALOG_BUTTON, TASKDIALOG_NOTIFICATIONS, TASKDIALOGCONFIG, TD_ERROR_ICON,
                TD_INFORMATION_ICON, TD_WARNING_ICON, TDF_ALLOW_DIALOG_CANCELLATION,
                TDF_SIZE_TO_CONTENT, TDN_BUTTON_CLICKED, TaskDialogIndirect,
            },
            Shell::{
                Common::COMDLG_FILTERSPEC, FOS_ALLOWMULTISELECT, FOS_FILEMUSTEXIST,
                FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, FileOpenDialog, FileSaveDialog,
                IFileOpenDialog, IFileSaveDialog, IShellItem, PathCchStripPrefix,
                SHCreateItemFromParsingName, SIGDN_FILESYSPATH,
            },
            WindowsAndMessaging::*,
        },
    },
    core::{BOOL, HRESULT, HSTRING, PCWSTR, w},
};

use crate::util::{ComApartment, null_terminated};
use crate::wrapper::SafeHwnd;

pub(crate) struct DialogOwner {
    hwnd: HWND,
    closed: Arc<AtomicBool>,
    serialization: Mutex<()>,
}

impl DialogOwner {
    pub(crate) fn new(hwnd: HWND) -> Rc<Self> {
        Rc::new(Self {
            hwnd,
            closed: Arc::new(AtomicBool::new(false)),
            serialization: Mutex::new(()),
        })
    }

    pub(crate) fn prompt(
        self: &Rc<Self>,
        executor: &ForegroundExecutor,
        level: PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> oneshot::Receiver<usize> {
        let (mut done_tx, done_rx) = oneshot::channel();
        let msg = msg.to_string();
        let detail = detail.map(str::to_owned);
        let answers = answers.to_vec();
        let dialog = show_dialog(Some(self.clone()), executor, move |handle| {
            task_dialog(handle, level, &msg, detail.as_deref(), &answers)
        });
        executor
            .spawn(async move {
                if let Either::Left((result, _)) = select(dialog, done_tx.cancellation()).await
                    && let Some(Some(clicked)) = result
                        .context("native dialog thread stopped")
                        .and_then(|result| result)
                        .log_err()
                {
                    done_tx.send(clicked).ok();
                }
            })
            .detach();

        done_rx
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    pub(crate) async fn when_idle(&self) {
        // After close(), queued requests cannot start a native dialog. Only the
        // active dialog can still use the HWND, and it holds this lock until exit.
        let _guard = self.serialization.lock().await;
    }
}

#[derive(Clone, Default)]
struct Cancellation {
    requested: Arc<AtomicBool>,
    owner_closed: Option<Arc<AtomicBool>>,
}

impl Cancellation {
    fn new(owner: Option<&DialogOwner>) -> Self {
        Self {
            owner_closed: owner.map(|owner| owner.closed.clone()),
            ..Self::default()
        }
    }

    fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
            || self
                .owner_closed
                .as_ref()
                .is_some_and(|closed| closed.load(Ordering::Acquire))
    }
}

/// Native modal loops may synchronously message their owner, so the foreground
/// thread must keep pumping messages rather than waiting for the dialog thread.
/// Holding the owner's lock through native completion also allows window
/// destruction to wait for the dialog without blocking the foreground thread.
pub(crate) fn show_dialog<T: Send + 'static>(
    owner: Option<Rc<DialogOwner>>,
    executor: &ForegroundExecutor,
    dialog: impl FnOnce(HWND) -> Result<T> + Send + 'static,
) -> oneshot::Receiver<Result<T>> {
    let (mut sender, receiver) = oneshot::channel();
    let cancellation = Cancellation::new(owner.as_deref());
    if cancellation.is_requested() {
        sender.send(Err(anyhow!("dialog owner has closed"))).ok();
        return receiver;
    }
    let hwnd = owner.as_ref().map(|owner| SafeHwnd::from(owner.hwnd));
    let dedicated = executor
        .background_executor()
        .dedicated()
        .name("windows-native-dialog");
    executor
        .spawn(async move {
            // Let Windows manage enabling and activating the owner. Overlapping
            // modal loops could otherwise re-enable it while another dialog is open.
            let serialization = if let Some(owner) = owner.as_ref() {
                match select(owner.serialization.lock(), sender.cancellation()).await {
                    Either::Left((guard, _)) => Some(guard),
                    Either::Right(((), _)) => return,
                }
            } else {
                None
            };
            if sender.is_canceled() || cancellation.is_requested() {
                return;
            }
            let (result_sender, mut result_receiver) = oneshot::channel();
            dedicated
                .spawn({
                    let cancellation = cancellation.clone();
                    move |_| async move {
                        let result = (|| {
                            let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
                            let _timer = CancellationTimer::new(cancellation.clone())?;
                            if cancellation.is_requested() {
                                return Err(anyhow!("dialog cancelled"));
                            }
                            let result = dialog(hwnd.map(|hwnd| hwnd.as_raw()).unwrap_or_default());
                            if cancellation.is_requested() {
                                return Err(anyhow!("dialog cancelled"));
                            }
                            result
                        })();
                        result_sender.send(result).ok();
                    }
                })
                .detach();
            let result = match select(&mut result_receiver, sender.cancellation()).await {
                Either::Left((result, _)) => result,
                Either::Right(((), _)) => {
                    cancellation.requested.store(true, Ordering::Release);
                    result_receiver.await
                }
            };
            // Neither launch another dialog nor destroy the owner until the
            // native loop exits, even if the caller no longer wants its result.
            drop(serialization);
            sender
                .send(result.unwrap_or_else(|error| Err(error.into())))
                .ok();
        })
        .detach();
    receiver
}

thread_local! {
    static CANCELLATION: RefCell<Option<Cancellation>> = const { RefCell::new(None) };
}

struct CancellationTimer(usize);

impl CancellationTimer {
    fn new(cancellation: Cancellation) -> Result<Self> {
        let timer = unsafe { SetTimer(None, 0, 100, Some(cancel_dialog)) };
        if timer == 0 {
            return Err(windows::core::Error::from_thread())
                .context("starting native dialog cancellation timer");
        }
        CANCELLATION.with(|slot| slot.replace(Some(cancellation)));
        Ok(Self(timer))
    }
}

impl Drop for CancellationTimer {
    fn drop(&mut self) {
        CANCELLATION.with(|slot| slot.take());
        unsafe { KillTimer(None, self.0).log_err() };
    }
}

unsafe extern "system" fn cancel_dialog(_: HWND, _: u32, _: usize, _: u32) {
    if cancellation_requested() {
        // SAFETY: `EnumThreadWindows` invokes `close_dialog` synchronously on this thread.
        unsafe {
            let _ = EnumThreadWindows(GetCurrentThreadId(), Some(close_dialog), LPARAM(0));
        }
    }
}

fn cancellation_requested() -> bool {
    CANCELLATION.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(Cancellation::is_requested)
    })
}

pub(crate) fn prompt_for_paths(
    owner: Option<Rc<DialogOwner>>,
    executor: &ForegroundExecutor,
    options: PathPromptOptions,
) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
    show_dialog(owner, executor, move |window| {
        file_open_dialog(options, window)
    })
}

/// Fails if `name` has a NUL, at which Windows would cut it off.
fn set_suggested_name(dialog: &IFileSaveDialog, name: &str) -> Result<()> {
    anyhow::ensure!(
        !name.contains('\0'),
        "The suggested file name contains a NUL"
    );
    // SAFETY: SetFileName copies the supplied null-terminated string.
    unsafe { dialog.SetFileName(&HSTRING::from(name)) }
        .context("failed to set file name")
        .log_err();
    Ok(())
}

pub(crate) fn prompt_for_new_path(
    owner: Option<Rc<DialogOwner>>,
    executor: &ForegroundExecutor,
    directory: &Path,
    suggested_name: Option<&str>,
) -> oneshot::Receiver<Result<Option<PathBuf>>> {
    let directory = directory.to_owned();
    let suggested_name = suggested_name.map(str::to_owned);
    show_dialog(owner, executor, move |window| {
        file_save_dialog(directory, suggested_name, window)
    })
}

fn file_open_dialog(options: PathPromptOptions, window: HWND) -> Result<Option<Vec<PathBuf>>> {
    // SAFETY: show_dialog initialized the dialog thread's COM apartment.
    let folder_dialog: IFileOpenDialog =
        unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_ALL)? };

    // Without this the user can pick items that have no path, such as "This PC".
    let mut dialog_options = FOS_FILEMUSTEXIST | FOS_FORCEFILESYSTEM;
    if options.multiple {
        dialog_options |= FOS_ALLOWMULTISELECT;
    }
    if options.directories {
        dialog_options |= FOS_PICKFOLDERS;
    }

    // SAFETY: The dialog copies its label and show_dialog keeps the owner alive through Show.
    unsafe {
        folder_dialog.SetOptions(dialog_options)?;

        if let Some(prompt) = options.prompt {
            folder_dialog.SetOkButtonLabel(&button_label(&prompt))?;
        }

        if let Err(error) = folder_dialog.Show(Some(window)) {
            if error.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
                return Ok(None);
            }
            return Err(error.into());
        }
    }

    // SAFETY: Show succeeded and the dialog and results belong to this COM apartment.
    let (results, file_count) = unsafe {
        let results = folder_dialog.GetResults()?;
        let count = results.GetCount()?;
        (results, count)
    };
    if file_count == 0 {
        return Ok(None);
    }

    let mut paths = Vec::with_capacity(file_count as usize);
    for i in 0..file_count {
        // SAFETY: The index is within the returned array's count.
        let item = unsafe { results.GetItemAt(i)? };
        paths.push(shell_item_path(&item)?);
    }

    Ok(Some(paths))
}

#[cfg(test)]
mod save_dialog_tests;

/// The app gets the chosen place as a path, which This PC or a phone don't have.
fn require_file_system(dialog: &IFileSaveDialog) -> Result<()> {
    use windows::Win32::UI::Shell::FOS_FORCEFILESYSTEM;

    // SAFETY: The dialog belongs to the calling thread.
    unsafe { dialog.SetOptions(dialog.GetOptions()? | FOS_FORCEFILESYSTEM) }?;
    Ok(())
}

fn file_save_dialog(
    directory: PathBuf,
    suggested_name: Option<String>,
    window: HWND,
) -> Result<Option<PathBuf>> {
    // SAFETY: show_dialog initialized the dialog thread's COM apartment.
    let dialog: IFileSaveDialog = unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };
    if !directory.as_os_str().is_empty() {
        set_dialog_folder(&dialog, &directory).log_err();
    }

    if let Some(suggested_name) = suggested_name {
        set_suggested_name(&dialog, &suggested_name)?;
    }

    let filters = [COMDLG_FILTERSPEC {
        pszName: w!("All files"),
        pszSpec: w!("*.*"),
    }];
    require_file_system(&dialog)?;
    // SAFETY: The filters and owner live through Show. GetResult follows a successful Show.
    let item = unsafe {
        dialog.SetFileTypes(&filters)?;
        if let Err(error) = dialog.Show(Some(window)) {
            if error.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
                return Ok(None);
            }
            return Err(error.into());
        }
        dialog.GetResult()?
    };
    shell_item_path(&item).map(Some)
}

fn set_dialog_folder(dialog: &IFileSaveDialog, directory: &Path) -> Result<()> {
    let full_path = directory
        .canonicalize()
        .context("failed to canonicalize directory")?;
    // Strip the verbatim prefix in UTF-16 so drive and UNC paths can contain lone surrogates.
    let mut path: Vec<u16> = full_path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: The writable, null-terminated path lives through both synchronous calls.
    let path_item: IShellItem = unsafe {
        PathCchStripPrefix(&mut path).ok()?;
        SHCreateItemFromParsingName(PCWSTR(path.as_ptr()), None)?
    };
    // SAFETY: Both COM objects belong to this dialog thread.
    unsafe { dialog.SetFolder(&path_item) }.context("failed to set dialog folder")
}

fn shell_item_path(item: &IShellItem) -> Result<PathBuf> {
    // SAFETY: The item belongs to the calling dialog thread's COM apartment.
    let path = unsafe { item.GetDisplayName(SIGDN_FILESYSPATH)? };
    anyhow::ensure!(!path.is_null(), "Shell item has no file system path");
    // SAFETY: GetDisplayName returns a null-terminated string allocated by the COM task allocator.
    unsafe {
        let result = OsString::from_wide(path.as_wide());
        CoTaskMemFree(Some(path.0.cast()));
        Ok(PathBuf::from(result))
    }
}

/// Native buttons take `&` as the mark of a keyboard mnemonic and show `&&` as a
/// single ampersand.
fn button_label(label: &str) -> HSTRING {
    HSTRING::from(label.replace('&', "&&"))
}

fn task_dialog(
    owner: HWND,
    level: PromptLevel,
    message: &str,
    detail: Option<&str>,
    answers: &[PromptButton],
) -> Result<Option<usize>> {
    let (title, icon) = match level {
        PromptLevel::Info => (w!("Info"), TD_INFORMATION_ICON),
        PromptLevel::Warning => (w!("Warning"), TD_WARNING_ICON),
        PromptLevel::Critical => (w!("Critical"), TD_ERROR_ICON),
    };
    let message = null_terminated(message);
    let detail = detail.map(null_terminated);
    let mut labels = Vec::with_capacity(answers.len());
    let mut buttons = Vec::with_capacity(answers.len());
    for (index, answer) in answers.iter().enumerate() {
        let label = button_label(answer.label());
        let standard_id = match answer {
            PromptButton::Ok(_) => Some(IDOK.0),
            PromptButton::Cancel(_) => Some(IDCANCEL.0),
            PromptButton::Other(_) => None,
        };
        // The clicked answer is found by ID, so only the first of a kind gets the standard one.
        let id = standard_id
            .filter(|&id| {
                buttons
                    .iter()
                    .all(|button: &TASKDIALOG_BUTTON| button.nButtonID != id)
            })
            // Win32 reserves low positive IDs for standard buttons.
            .unwrap_or(-(index as i32) - 1);
        buttons.push(TASKDIALOG_BUTTON {
            nButtonID: id,
            pszButtonText: PCWSTR::from_raw(label.as_ptr()),
        });
        labels.push(label);
    }
    let mut config = TASKDIALOGCONFIG {
        cbSize: std::mem::size_of::<TASKDIALOGCONFIG>() as _,
        hwndParent: owner,
        dwFlags: TDF_ALLOW_DIALOG_CANCELLATION | TDF_SIZE_TO_CONTENT,
        pszWindowTitle: title,
        pszMainInstruction: PCWSTR::from_raw(message.as_ptr()),
        cButtons: buttons.len() as _,
        pButtons: buttons.as_ptr(),
        pfCallback: Some(task_dialog_callback),
        lpCallbackData: answers.iter().any(PromptButton::is_cancel) as isize,
        ..Default::default()
    };
    config.Anonymous1.pszMainIcon = icon;
    if let Some(detail) = &detail {
        config.pszContent = PCWSTR::from_raw(detail.as_ptr());
    }
    let mut clicked = 0;
    // SAFETY: The owner, strings, labels and button array outlive the synchronous modal call.
    unsafe { TaskDialogIndirect(&config, Some(&mut clicked), None, None) }
        .context("unable to create task dialog")?;
    Ok(buttons
        .iter()
        .position(|button| button.nButtonID == clicked))
}

unsafe extern "system" fn task_dialog_callback(
    _: HWND,
    notification: TASKDIALOG_NOTIFICATIONS,
    button: WPARAM,
    _: LPARAM,
    has_cancel_button: isize,
) -> HRESULT {
    // WM_CLOSE requires TDF_ALLOW_DIALOG_CANCELLATION, which also enables Esc/X.
    // Only allow those user gestures when the prompt offered a Cancel button.
    if notification == TDN_BUTTON_CLICKED
        && button.0 == IDCANCEL.0 as usize
        && has_cancel_button == 0
        && !cancellation_requested()
    {
        S_FALSE
    } else {
        S_OK
    }
}

unsafe extern "system" fn close_dialog(hwnd: HWND, _: LPARAM) -> BOOL {
    // Shell dialogs can open further modal dialogs. Close only dialog windows
    // on this dedicated thread, not hidden COM infrastructure windows.
    let mut class_name = [0u16; 32];
    let length = unsafe { GetClassNameW(hwnd, &mut class_name) } as usize;
    let dialog_class = w!("#32770");
    if class_name.get(..length) == Some(unsafe { dialog_class.as_wide() }) {
        unsafe { PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)).log_err() };
    }
    TRUE
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt as _;

    fn temp_path_with_surrogate(unit: u16) -> PathBuf {
        let mut name = OsString::from(format!("gpui-dialog-{}-", std::process::id()));
        name.push(OsString::from_wide(&[unit]));
        std::env::temp_dir().join(name)
    }

    #[test]
    fn shell_item_preserves_unpaired_surrogates() -> Result<()> {
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        let file = temp_path_with_surrogate(0xd800).with_extension("txt");
        std::fs::File::create_new(&file)?;
        let _cleanup = gpui_util::defer(|| {
            std::fs::remove_file(&file).log_err();
        });

        // SAFETY: COM is initialized and the shell copies the path during the call.
        let item: IShellItem =
            unsafe { SHCreateItemFromParsingName(&HSTRING::from(file.as_os_str()), None)? };
        assert_eq!(
            shell_item_path(&item)?.canonicalize()?,
            file.canonicalize()?
        );
        Ok(())
    }

    #[test]
    fn save_dialog_opens_in_a_folder_with_unpaired_surrogates() -> Result<()> {
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        let folder = temp_path_with_surrogate(0xdc00);
        std::fs::create_dir(&folder)?;
        let _cleanup = gpui_util::defer(|| {
            std::fs::remove_dir(&folder).log_err();
        });
        // SAFETY: COM is initialized on this thread, and the dialog is never shown.
        let dialog: IFileSaveDialog =
            unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };

        set_dialog_folder(&dialog, &folder)?;
        // SAFETY: The dialog belongs to this thread.
        let shown = shell_item_path(&unsafe { dialog.GetFolder()? })?;
        assert_eq!(shown.canonicalize()?, folder.canonicalize()?);
        Ok(())
    }

    #[test]
    fn task_dialog_cancellation_requires_cancel_button_or_internal_request() {
        let cancellation = Cancellation::default();
        CANCELLATION.with(|slot| slot.replace(Some(cancellation.clone())));
        for internally_cancelled in [false, true] {
            cancellation
                .requested
                .store(internally_cancelled, Ordering::Release);
            for has_cancel_button in [false, true] {
                for button in [IDCANCEL.0, IDOK.0, -1] {
                    let result = unsafe {
                        task_dialog_callback(
                            HWND::default(),
                            TDN_BUTTON_CLICKED,
                            WPARAM(button as usize),
                            LPARAM(0),
                            has_cancel_button as isize,
                        )
                    };
                    let should_veto =
                        button == IDCANCEL.0 && !has_cancel_button && !internally_cancelled;
                    assert_eq!(result, if should_veto { S_FALSE } else { S_OK });
                }
            }
        }
        CANCELLATION.with(|slot| slot.take());
    }

    #[test]
    fn closing_owner_cancels_every_outstanding_dialog() {
        let owner = DialogOwner::new(HWND::default());
        let first = Cancellation::new(Some(&owner));
        let second = Cancellation::new(Some(&owner));
        assert!(!first.is_requested());
        assert!(!second.is_requested());

        owner.close();
        owner.close();

        assert!(first.is_requested());
        assert!(second.is_requested());
        assert!(Cancellation::new(Some(&owner)).is_requested());
    }

    #[test]
    fn closed_owner_waits_for_active_dialog_but_queued_requests_stay_cancelled() {
        let owner = DialogOwner::new(HWND::default());
        let active = owner.serialization.try_lock().expect("first dialog");
        let queued = Cancellation::new(Some(&owner));

        owner.close();
        assert!(owner.when_idle().now_or_never().is_none());
        drop(active);
        assert!(owner.when_idle().now_or_never().is_some());

        let _guard = owner.serialization.try_lock().expect("queued request");
        assert!(queued.is_requested());
    }

    #[test]
    fn cancelling_one_request_does_not_cancel_its_owner_or_other_requests() {
        let owner = DialogOwner::new(HWND::default());
        let first = Cancellation::new(Some(&owner));
        let second = Cancellation::new(Some(&owner));
        first.requested.store(true, Ordering::Release);
        assert!(first.is_requested());
        assert!(!second.is_requested());
        assert!(!owner.closed.load(Ordering::Acquire));
    }

    #[test]
    fn dialogs_serialize_per_owner() {
        let owner = DialogOwner::new(HWND::default());
        let other_owner = DialogOwner::new(HWND::default());
        let guard = owner.serialization.try_lock().expect("first dialog");

        assert!(owner.serialization.try_lock().is_none());
        assert!(other_owner.serialization.try_lock().is_some());
        drop(guard);
        assert!(owner.serialization.try_lock().is_some());
    }

    #[test]
    fn ownerless_request_can_be_cancelled_without_a_window() {
        let cancellation = Cancellation::new(None);
        assert!(!cancellation.is_requested());
        cancellation.requested.store(true, Ordering::Release);
        assert!(cancellation.is_requested());
    }

    #[test]
    fn save_dialog_opens_in_a_network_folder() -> Result<()> {
        // Every drive has an administrative share, which only administrators can open.
        let drive = std::env::var("SystemDrive")?.replace(':', "$");
        let folder = PathBuf::from(format!(r"\\localhost\{drive}\Users"));
        if std::fs::metadata(&folder).is_err() {
            eprintln!("skipped: cannot open {}", folder.display());
            return Ok(());
        }
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        // SAFETY: COM is initialized on this thread, and the dialog is never shown.
        let dialog: IFileSaveDialog =
            unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };

        set_dialog_folder(&dialog, &folder)?;

        // SAFETY: The dialog belongs to this thread.
        let shown = shell_item_path(&unsafe { dialog.GetFolder()? })?;
        assert!(
            shown.as_os_str().eq_ignore_ascii_case(folder.as_os_str()),
            "{}",
            shown.display()
        );
        Ok(())
    }

    #[test]
    fn prompt_buttons_show_ampersands() -> Result<()> {
        use windows::{
            Win32::{
                System::Variant::VARIANT,
                UI::Accessibility::{AccessibleObjectFromWindow, IAccessible},
            },
            core::Interface as _,
        };

        thread_local! {
            static SHOWN: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        }

        /// Reads the label the way it is shown, with mnemonic marks resolved.
        unsafe extern "system" fn read_button(hwnd: HWND, _: LPARAM) -> BOOL {
            let mut class_name = [0u16; 32];
            // SAFETY: The enumerated child window is live and the buffer is writable.
            let length = unsafe { GetClassNameW(hwnd, &mut class_name) } as usize;
            if String::from_utf16_lossy(&class_name[..length]) == "Button" {
                let mut object = std::ptr::null_mut();
                // SAFETY: On success `object` holds an owned reference of the requested interface.
                let name = unsafe {
                    AccessibleObjectFromWindow(
                        hwnd,
                        OBJID_CLIENT.0 as u32,
                        &IAccessible::IID,
                        &mut object,
                    )
                    .and_then(|()| {
                        IAccessible::from_raw(object)
                            .get_accName(&VARIANT::from(CHILDID_SELF as i32))
                    })
                };
                SHOWN.with_borrow_mut(|shown| {
                    shown.push(name.map_or_else(|error| error.to_string(), |name| name.to_string()))
                });
            }
            TRUE
        }

        unsafe extern "system" fn read_buttons(hwnd: HWND, lparam: LPARAM) -> BOOL {
            // SAFETY: The enumerated window belongs to this thread.
            unsafe {
                let _ = EnumChildWindows(Some(hwnd), Some(read_button), lparam);
                close_dialog(hwnd, lparam)
            }
        }

        unsafe extern "system" fn read_dialog(_: HWND, _: u32, _: usize, _: u32) {
            if SHOWN.with_borrow(Vec::is_empty) {
                // SAFETY: The callback only visits windows of the calling thread.
                let _ = unsafe {
                    EnumThreadWindows(GetCurrentThreadId(), Some(read_buttons), LPARAM(0))
                };
            }
        }

        let _serialized = crate::WindowsPlatform::lock_desktop_for_test();
        let _desktop = crate::window::tests::private_desktop()?;
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        // SAFETY: The timer runs on this thread, inside the dialog's modal loop.
        let timer = unsafe { SetTimer(None, 0, 100, Some(read_dialog)) };
        let answer = task_dialog(
            HWND::default(),
            PromptLevel::Info,
            "Unsaved changes",
            None,
            &[
                PromptButton::new("Save & Close"),
                PromptButton::new("R&D"),
                PromptButton::cancel("Cancel"),
            ],
        );
        // SAFETY: The timer was created above on this thread.
        unsafe { KillTimer(None, timer)? };

        assert_eq!(answer?, Some(2));
        assert_eq!(SHOWN.take(), ["Save & Close", "R&D", "Cancel"]);
        Ok(())
    }

    #[test]
    fn folder_picker_refuses_folders_without_a_path() -> Result<()> {
        use std::cell::Cell;
        use windows::Win32::UI::Input::KeyboardAndMouse::SetActiveWindow;

        thread_local! {
            static TICKS: Cell<u32> = const { Cell::new(0) };
        }

        unsafe extern "system" fn enter_this_pc(hwnd: HWND, _: LPARAM) -> BOOL {
            let mut class_name = [0u16; 32];
            // SAFETY: The enumerated child window is live and the buffer is writable.
            let length = unsafe { GetClassNameW(hwnd, &mut class_name) } as usize;
            if String::from_utf16_lossy(&class_name[..length]) == "Edit" {
                let this_pc = w!("::{20D04FE0-3AEA-1069-A2D8-08002B30309D}");
                // SAFETY: The control copies the static, null-terminated string.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_SETTEXT,
                        None,
                        Some(LPARAM(this_pc.as_ptr() as isize)),
                    )
                };
            }
            TRUE
        }

        unsafe extern "system" fn select_in_dialog(hwnd: HWND, lparam: LPARAM) -> BOOL {
            // SAFETY: The enumerated window belongs to this thread.
            unsafe {
                if TICKS.get() > 30 {
                    return close_dialog(hwnd, lparam);
                }
                if TICKS.get().is_multiple_of(10)
                    && let Ok(select) = GetDlgItem(Some(hwnd), IDOK.0)
                {
                    // `BM_CLICK` can fail while the dialog is inactive.
                    let _ = SetActiveWindow(hwnd);
                    let _ = EnumChildWindows(Some(hwnd), Some(enter_this_pc), lparam);
                    SendMessageW(select, BM_CLICK, None, None);
                }
            }
            TRUE
        }

        unsafe extern "system" fn select_this_pc(_: HWND, _: u32, _: usize, _: u32) {
            TICKS.set(TICKS.get() + 1);
            // SAFETY: The callback only visits windows of the calling thread.
            let _ = unsafe {
                EnumThreadWindows(GetCurrentThreadId(), Some(select_in_dialog), LPARAM(0))
            };
        }

        let _serialized = crate::WindowsPlatform::lock_desktop_for_test();
        let _desktop = crate::window::tests::private_desktop()?;
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        // SAFETY: The timer runs on this thread, inside the dialog's modal loop.
        let timer = unsafe { SetTimer(None, 0, 100, Some(select_this_pc)) };
        let picked = file_open_dialog(
            PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: None,
            },
            HWND::default(),
        );
        // SAFETY: The timer was created above on this thread.
        unsafe { KillTimer(None, timer)? };

        // The dialog stays open until the timer cancels it.
        assert_eq!(picked?, None);
        Ok(())
    }

    #[test]
    fn prompt_returns_the_index_of_the_clicked_button() -> Result<()> {
        use std::cell::Cell;
        use windows::Win32::UI::Input::KeyboardAndMouse::SetActiveWindow;

        thread_local! {
            static TARGET: RefCell<String> = const { RefCell::new(String::new()) };
            static TICKS: Cell<u32> = const { Cell::new(0) };
        }

        unsafe extern "system" fn click_button(hwnd: HWND, _: LPARAM) -> BOOL {
            let mut text = [0u16; 32];
            // SAFETY: The enumerated child window is live and the buffer is writable.
            let length = unsafe { GetWindowTextW(hwnd, &mut text) } as usize;
            if TARGET.with_borrow(|target| *target == String::from_utf16_lossy(&text[..length])) {
                // SAFETY: The button belongs to this thread.
                unsafe { SendMessageW(hwnd, BM_CLICK, None, None) };
                return false.into();
            }
            TRUE
        }

        unsafe extern "system" fn click_in_dialog(hwnd: HWND, lparam: LPARAM) -> BOOL {
            // SAFETY: The enumerated window belongs to this thread.
            unsafe {
                // `BM_CLICK` can fail while the dialog is inactive.
                let _ = SetActiveWindow(hwnd);
                let _ = EnumChildWindows(Some(hwnd), Some(click_button), lparam);
                // Close the dialog rather than hang if the click never ends it.
                if TICKS.get() > 50 {
                    let _ = close_dialog(hwnd, lparam);
                }
            }
            TRUE
        }

        unsafe extern "system" fn click_target(_: HWND, _: u32, _: usize, _: u32) {
            TICKS.set(TICKS.get() + 1);
            // SAFETY: The callback only visits windows of the calling thread.
            let _ = unsafe {
                EnumThreadWindows(GetCurrentThreadId(), Some(click_in_dialog), LPARAM(0))
            };
        }

        let _serialized = crate::WindowsPlatform::lock_desktop_for_test();
        let _desktop = crate::window::tests::private_desktop()?;
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        let answers = [
            PromptButton::ok("Keep"),
            PromptButton::ok("Keep all"),
            PromptButton::cancel("Skip"),
            PromptButton::cancel("Skip all"),
        ];
        let mut returned = Vec::new();
        for answer in &answers {
            TARGET.with_borrow_mut(|target| *target = answer.label().to_string());
            TICKS.set(0);
            // SAFETY: The timer runs on this thread, inside the dialog's modal loop.
            let timer = unsafe { SetTimer(None, 0, 100, Some(click_target)) };
            let clicked = task_dialog(
                HWND::default(),
                PromptLevel::Info,
                "Replace files?",
                None,
                &answers,
            );
            // SAFETY: The timer was created above on this thread.
            unsafe { KillTimer(None, timer)? };
            returned.push(clicked?);
        }

        assert_eq!(returned, [Some(0), Some(1), Some(2), Some(3)]);
        Ok(())
    }

    #[test]
    fn save_dialog_rejects_a_truncated_suggestion() -> Result<()> {
        let _apartment = ComApartment::new(COINIT_APARTMENTTHREADED)?;
        // SAFETY: COM is initialized on this thread, and the dialog is never shown.
        let dialog: IFileSaveDialog =
            unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };
        set_suggested_name(&dialog, "Фото & video 🐈.png")?;
        for name in ["invoice\0.pdf", "\0empty", "photo.jpg\0"] {
            assert!(set_suggested_name(&dialog, name).is_err(), "{name:?}");
        }
        Ok(())
    }
}
