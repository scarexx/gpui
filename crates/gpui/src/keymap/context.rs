use crate::SharedString;
use anyhow::{Context as _, Result};
use gpui_util::collections::FxHashMap;
use std::{fmt, ptr};

/// A datastructure for resolving whether an action should be dispatched
/// at this point in the element tree. Contains a set of identifiers
/// and/or key value pairs representing the current context for the
/// keymap.
#[derive(Clone, Default, Eq, PartialEq, Hash)]
pub struct KeyContext(Vec<ContextEntry>);

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
/// An entry in a KeyContext
pub struct ContextEntry {
    /// The key (or name if no value)
    pub key: SharedString,
    /// The value
    pub value: Option<SharedString>,
}

impl<'a> TryFrom<&'a str> for KeyContext {
    type Error = anyhow::Error;

    fn try_from(value: &'a str) -> Result<Self> {
        Self::parse(value)
    }
}

impl KeyContext {
    /// Initializes a key context with the supplied host operating system.
    pub fn new_with_defaults(os: crate::OperatingSystem) -> Self {
        let mut context = Self::default();
        context.set(
            "os",
            match os {
                crate::OperatingSystem::Mac => "macos",
                crate::OperatingSystem::Linux
                | crate::OperatingSystem::FreeBsd
                | crate::OperatingSystem::Illumos => "linux",
                crate::OperatingSystem::Windows => "windows",
                crate::OperatingSystem::Ios => "ios",
                crate::OperatingSystem::Android => "android",
                crate::OperatingSystem::Unknown => "unknown",
            },
        );
        context
    }

    /// Returns the primary context entry (usually the name of the component)
    pub fn primary(&self) -> Option<&ContextEntry> {
        self.0.iter().find(|p| p.value.is_none())
    }

    /// Returns everything except the primary context entry.
    pub fn secondary(&self) -> impl Iterator<Item = &ContextEntry> {
        let primary = self.primary();
        self.0.iter().filter(move |&p| Some(p) != primary)
    }

    /// Parse a key context from a string.
    /// The key context format is very simple:
    /// - either a single identifier, such as `StatusBar`
    /// - or a key value pair, such as `mode = visible`
    /// - separated by whitespace, such as `StatusBar mode = visible`
    pub fn parse(source: &str) -> Result<Self> {
        let mut context = Self::default();
        let mut source = skip_whitespace(source);
        while !source.is_empty() {
            let (key, rest) = take_identifier(source, is_identifier_char);
            anyhow::ensure!(!key.is_empty(), "unexpected character in {rest:?}");
            if let Some(suffix) = rest.strip_prefix('=') {
                let (value, rest) = take_identifier(skip_whitespace(suffix), is_identifier_char);
                anyhow::ensure!(!value.is_empty(), "unexpected character in {rest:?}");
                context.set(key, value);
                source = rest;
            } else {
                context.add(key);
                source = rest;
            }
        }
        Ok(context)
    }

    /// Check if this context is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Clear this context.
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Extend this context with another context.
    pub fn extend(&mut self, other: &Self) {
        for entry in &other.0 {
            if !self.contains(&entry.key) {
                self.0.push(entry.clone());
            }
        }
    }

    /// Add an identifier to this context, if it's not already in this context.
    pub fn add<I: Into<SharedString>>(&mut self, identifier: I) {
        let key = identifier.into();

        if !self.contains(&key) {
            self.0.push(ContextEntry { key, value: None })
        }
    }

    /// Set a key value pair in this context, if it's not already set.
    pub fn set<S1: Into<SharedString>, S2: Into<SharedString>>(&mut self, key: S1, value: S2) {
        let key = key.into();
        if !self.contains(&key) {
            self.0.push(ContextEntry {
                key,
                value: Some(value.into()),
            })
        }
    }

    /// Check if this context contains a given identifier or key.
    pub fn contains(&self, key: &str) -> bool {
        self.0.iter().any(|entry| entry.key.as_ref() == key)
    }

    /// Get the associated value for a given identifier or key.
    pub fn get(&self, key: &str) -> Option<&SharedString> {
        self.0
            .iter()
            .find(|entry| entry.key.as_ref() == key)?
            .value
            .as_ref()
    }
}

impl fmt::Debug for KeyContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut entries = self.0.iter().peekable();
        while let Some(entry) = entries.next() {
            if let Some(ref value) = entry.value {
                write!(f, "{}={}", entry.key, value)?;
            } else {
                write!(f, "{}", entry.key)?;
            }
            if entries.peek().is_some() {
                write!(f, " ")?;
            }
        }
        Ok(())
    }
}

/// A datastructure for resolving whether an action should be dispatched
/// Representing a small language for describing which contexts correspond
/// to which actions.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum KeyBindingContextPredicate {
    /// A predicate that will match a given identifier.
    Identifier(SharedString),
    /// A predicate that will match a given key-value pair.
    Equal(SharedString, SharedString),
    /// A predicate that will match a given key-value pair not being present.
    NotEqual(SharedString, SharedString),
    /// A predicate that will match a given predicate appearing below another predicate.
    /// in the element tree
    Descendant(
        Box<KeyBindingContextPredicate>,
        Box<KeyBindingContextPredicate>,
    ),
    /// Predicate that will invert another predicate.
    Not(Box<KeyBindingContextPredicate>),
    /// A predicate that will match if both of its children match.
    And(
        Box<KeyBindingContextPredicate>,
        Box<KeyBindingContextPredicate>,
    ),
    /// A predicate that will match if either of its children match.
    Or(
        Box<KeyBindingContextPredicate>,
        Box<KeyBindingContextPredicate>,
    ),
}

type PredicateMatches = Option<
    FxHashMap<
        (
            *const KeyBindingContextPredicate,
            Option<*const [KeyContext]>,
            *const [KeyContext],
        ),
        bool,
    >,
>;

impl fmt::Display for KeyBindingContextPredicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identifier(name) => write!(f, "{name}"),
            Self::Equal(left, right) => write!(f, "{left} == {right}"),
            Self::NotEqual(left, right) => write!(f, "{left} != {right}"),
            // `>` groups to the left, so only a nested child needs parentheses.
            Self::Descendant(parent, child) => match child.as_ref() {
                Self::Descendant(..) => write!(f, "{parent} > ({child})"),
                Self::Identifier(_)
                | Self::Equal(..)
                | Self::NotEqual(..)
                | Self::Not(_)
                | Self::And(..)
                | Self::Or(..) => write!(f, "{parent} > {child}"),
            },
            Self::Not(pred) => match pred.as_ref() {
                Self::Identifier(name) => write!(f, "!{name}"),
                Self::Equal(..)
                | Self::NotEqual(..)
                | Self::Descendant(..)
                | Self::Not(_)
                | Self::And(..)
                | Self::Or(..) => write!(f, "!({pred})"),
            },
            Self::And(..) => self.fmt_joined(f, " && ", LogicalOperator::And, |node| {
                matches!(node, Self::Or(..) | Self::Descendant(..))
            }),
            Self::Or(..) => self.fmt_joined(f, " || ", LogicalOperator::Or, |node| {
                matches!(node, Self::And(..) | Self::Descendant(..))
            }),
        }
    }
}

impl KeyBindingContextPredicate {
    /// Parse a string in the same format as the keymap's context field.
    ///
    /// A basic equivalence check against a set of identifiers can performed by
    /// simply writing a string:
    ///
    /// `StatusBar` -> A predicate that will match a context with the identifier `StatusBar`
    ///
    /// You can also specify a key-value pair:
    ///
    /// `mode == visible` -> A predicate that will match a context with the key `mode`
    ///                      with the value `visible`
    ///
    /// And a logical operations combining these two checks:
    ///
    /// `StatusBar && mode == visible` -> A predicate that will match a context with the
    ///                                   identifier `StatusBar` and the key `mode`
    ///                                   with the value `visible`
    ///
    ///
    /// There is also a special child `>` operator that will match a predicate that is
    /// below another predicate:
    ///
    /// `StatusBar > mode == visible` -> A predicate that will match a context identifier `StatusBar`
    ///                                  and a child context that has the key `mode` with the
    ///                                  value `visible`
    ///
    /// This syntax supports `!=`, `||` and `&&` as logical operators.
    /// You can also preface an operation or check with a `!` to negate it.
    pub fn parse(source: &str) -> Result<Self> {
        let source = skip_whitespace(source);
        let (predicate, rest) = Self::parse_expr(source, 0)?;
        if let Some(next) = rest.chars().next() {
            anyhow::bail!("unexpected character '{next:?}'");
        } else {
            Ok(predicate)
        }
    }

    /// Find the deepest depth at which the predicate matches.
    pub fn depth_of(&self, contexts: &[KeyContext]) -> Option<usize> {
        if contexts.is_empty() {
            return self.eval(contexts).then_some(0);
        }
        // Test both sides of a conjunction at the same depth. Only compound predicates
        // need to recurse into the stack, including contexts below the current one.
        let (first, second) = match self {
            Self::And(left, right) => (left.as_ref(), Some(right.as_ref())),
            _ => (self, None),
        };
        let mut predicate_matches = None;
        for depth in (1..=contexts.len()).rev() {
            let context = &contexts[depth - 1];
            let mut matches = |predicate: &Self| match predicate {
                Self::Identifier(name) => context.contains(name),
                Self::Equal(key, value) => context.get(key) == Some(value),
                Self::NotEqual(key, value) => context.get(key) != Some(value),
                _ => predicate.eval_with_matches(
                    &contexts[..depth],
                    contexts,
                    &mut predicate_matches,
                ),
            };
            if matches(first) && second.is_none_or(matches) {
                return Some(depth);
            }
        }
        None
    }

    /// Eval a predicate against a set of contexts, arranged from lowest to highest.
    pub fn eval(&self, contexts: &[KeyContext]) -> bool {
        // With no key context at all, match as in an empty one, so that negations hold.
        let empty = [KeyContext::default()];
        let contexts = if contexts.is_empty() {
            &empty
        } else {
            contexts
        };
        self.eval_inner(contexts, contexts)
    }

    /// Eval a predicate against a set of contexts, arranged from lowest to highest.
    pub fn eval_inner(&self, contexts: &[KeyContext], all_contexts: &[KeyContext]) -> bool {
        self.eval_with_matches(contexts, all_contexts, &mut None)
    }

    fn eval_with_matches(
        &self,
        contexts: &[KeyContext],
        all_contexts: &[KeyContext],
        predicate_matches: &mut PredicateMatches,
    ) -> bool {
        let Some(context) = contexts.last() else {
            return false;
        };
        match self {
            Self::Identifier(name) => context.contains(name),
            Self::Equal(left, right) => context
                .get(left)
                .map(|value| value == right)
                .unwrap_or(false),
            Self::NotEqual(left, right) => context
                .get(left)
                .map(|value| value != right)
                .unwrap_or(true),
            Self::Not(pred) => {
                // На разных глубинах отрицание проверяет один и тот же полный суффикс.
                self.memoized_match(None, all_contexts, predicate_matches, |predicate_matches| {
                    // An identifier only needs the current context, not each prefix of the stack.
                    if let Self::Identifier(name) = pred.as_ref() {
                        return !all_contexts.iter().any(|context| context.contains(name));
                    }
                    !(1..=all_contexts.len()).any(|depth| {
                        pred.eval_with_matches(
                            &all_contexts[..depth],
                            all_contexts,
                            predicate_matches,
                        )
                    })
                })
            }
            Self::Descendant(parent, child) => self.memoized_match(
                Some(contexts),
                all_contexts,
                predicate_matches,
                |predicate_matches| {
                    let mut retrying = false;
                    for i in 0..contexts.len() - 1 {
                        if !parent.eval_with_matches(
                            &contexts[..=i],
                            all_contexts,
                            predicate_matches,
                        ) {
                            continue;
                        }
                        // При повторном поиске вложенные условия могут проверять те же срезы.
                        if retrying {
                            predicate_matches.get_or_insert_with(FxHashMap::default);
                        }
                        if child.eval_with_matches(
                            &contexts[i + 1..],
                            &all_contexts[i + 1..],
                            predicate_matches,
                        ) {
                            return true;
                        }
                        if !retrying
                            && (!child.can_match_in_narrower_scope()
                                || !child.last_context_can_match(context))
                        {
                            return false;
                        }
                        retrying = true;
                    }
                    false
                },
            ),
            Self::And(left, right) => {
                left.eval_with_matches(contexts, all_contexts, predicate_matches)
                    && right.eval_with_matches(contexts, all_contexts, predicate_matches)
            }
            Self::Or(left, right) => {
                left.eval_with_matches(contexts, all_contexts, predicate_matches)
                    || right.eval_with_matches(contexts, all_contexts, predicate_matches)
            }
        }
    }

    fn memoized_match(
        &self,
        contexts: Option<&[KeyContext]>,
        all_contexts: &[KeyContext],
        predicate_matches: &mut PredicateMatches,
        evaluate: impl FnOnce(&mut PredicateMatches) -> bool,
    ) -> bool {
        let key = (
            ptr::from_ref(self),
            contexts.map(ptr::from_ref),
            ptr::from_ref(all_contexts),
        );
        if let Some(&matches) = predicate_matches.as_ref().and_then(|cache| cache.get(&key)) {
            return matches;
        }
        let matches = evaluate(predicate_matches);
        if let Some(cache) = predicate_matches {
            cache.insert(key, matches);
        }
        matches
    }

    // Удаление внешних контекстов не меняет последний контекст и суффикс
    // под каждым оставшимся предком. Новое совпадение может появиться
    // из-за отрицания, в том числе в условии для предка.
    fn can_match_in_narrower_scope(&self) -> bool {
        match self {
            Self::Identifier(_) | Self::Equal(_, _) | Self::NotEqual(_, _) => false,
            Self::Not(_) => true,
            Self::Descendant(parent, _) => parent.can_match_in_narrower_scope(),
            Self::And(left, right) | Self::Or(left, right) => {
                left.can_match_in_narrower_scope() || right.can_match_in_narrower_scope()
            }
        }
    }

    // Условия последнего контекста сохраняются при переходе к любому внутреннему предку.
    fn last_context_can_match(&self, context: &KeyContext) -> bool {
        match self {
            Self::Identifier(_) | Self::Equal(_, _) | Self::NotEqual(_, _) => {
                self.eval(std::slice::from_ref(context))
            }
            Self::Not(_) => true,
            Self::Descendant(_, child) => child.last_context_can_match(context),
            Self::And(left, right) => {
                left.last_context_can_match(context) && right.last_context_can_match(context)
            }
            Self::Or(left, right) => {
                left.last_context_can_match(context) || right.last_context_can_match(context)
            }
        }
    }

    /// Returns whether or not this predicate matches all possible contexts matched by
    /// the other predicate.
    pub fn is_superset(&self, other: &Self) -> bool {
        let excludes_the_same_value = matches!(
            (self, other),
            (Self::NotEqual(key, value), Self::Not(excluded))
                if matches!(&**excluded, Self::Equal(k, v) if k == key && v == value)
        );
        if self == other || excludes_the_same_value {
            return true;
        }

        if let KeyBindingContextPredicate::Or(left, right) = other {
            return self.is_superset(left) && self.is_superset(right);
        }

        let covered_by_operands = match self {
            KeyBindingContextPredicate::Or(left, right) => {
                left.is_superset(other) || right.is_superset(other)
            }
            KeyBindingContextPredicate::And(left, right) => {
                left.is_superset(other) && right.is_superset(other)
            }
            KeyBindingContextPredicate::Identifier(_)
            | KeyBindingContextPredicate::Equal(_, _)
            | KeyBindingContextPredicate::NotEqual(_, _)
            | KeyBindingContextPredicate::Descendant(_, _)
            | KeyBindingContextPredicate::Not(_) => false,
        };
        if covered_by_operands {
            return true;
        }

        match other {
            KeyBindingContextPredicate::Descendant(parent, child) => {
                if let KeyBindingContextPredicate::Descendant(self_parent, self_child) = self
                    && ((self_parent.is_superset(parent) && self_child.is_superset(child))
                        || ((matches!(parent.as_ref(), Self::Descendant(..))
                            || matches!(child.as_ref(), Self::Descendant(..)))
                            && self.descendant_chain_is_superset(other)))
                {
                    return true;
                }
                // The child only sees the contexts below its parent, but a negation in
                // `self` also sees the ones above it.
                !self.can_match_in_narrower_scope() && self.is_superset(child)
            }
            KeyBindingContextPredicate::And(left, right) => {
                self.is_superset(left) || self.is_superset(right)
            }
            KeyBindingContextPredicate::Identifier(_) => false,
            KeyBindingContextPredicate::Equal(key, value) => match self {
                KeyBindingContextPredicate::Identifier(name) => name == key,
                KeyBindingContextPredicate::NotEqual(name, excluded) => {
                    name == key && excluded != value
                }
                KeyBindingContextPredicate::Equal(_, _)
                | KeyBindingContextPredicate::Descendant(_, _)
                | KeyBindingContextPredicate::Not(_)
                | KeyBindingContextPredicate::And(_, _)
                | KeyBindingContextPredicate::Or(_, _) => false,
            },
            KeyBindingContextPredicate::NotEqual(_, _) => false,
            KeyBindingContextPredicate::Not(_) => false,
            KeyBindingContextPredicate::Or(_, _) => false,
        }
    }

    fn descendant_chain_is_superset(&self, other: &Self) -> bool {
        let mut self_steps = smallvec::SmallVec::<[&Self; 4]>::new();
        let mut other_steps = smallvec::SmallVec::<[&Self; 4]>::new();
        self.push_descendant_steps(&mut self_steps);
        other.push_descendant_steps(&mut other_steps);
        if self_steps.len() > other_steps.len() {
            return false;
        }
        let mut matched = smallvec::SmallVec::<[bool; 4]>::from_elem(false, other_steps.len());
        for (i, step) in self_steps.iter().enumerate() {
            if step.can_match_in_narrower_scope() {
                for j in (0..other_steps.len()).rev() {
                    let prev = if j == 0 { i == 0 } else { matched[j - 1] };
                    matched[j] = prev && step.is_superset(other_steps[j]);
                }
            } else {
                let mut prev_matched = i == 0;
                for (slot, other_step) in matched.iter_mut().zip(&other_steps) {
                    let was_matched = *slot;
                    *slot = prev_matched && step.is_superset(other_step);
                    prev_matched |= was_matched;
                }
            }
        }
        matched.last().copied().unwrap_or(false)
    }

    fn push_descendant_steps<'a>(&'a self, steps: &mut smallvec::SmallVec<[&'a Self; 4]>) {
        if let Self::Descendant(parent, child) = self {
            parent.push_descendant_steps(steps);
            child.push_descendant_steps(steps);
        } else {
            steps.push(self);
        }
    }

    fn parse_expr(mut source: &str, min_precedence: u32) -> anyhow::Result<(Self, &str)> {
        type Op = fn(
            KeyBindingContextPredicate,
            KeyBindingContextPredicate,
        ) -> Result<KeyBindingContextPredicate>;

        let (mut predicate, rest) = Self::parse_primary(source)?;
        source = rest;

        'parse: loop {
            for (operator, precedence, constructor) in [
                (">", PRECEDENCE_CHILD, Self::new_child as Op),
                ("&&", PRECEDENCE_AND, Self::new_and as Op),
                ("||", PRECEDENCE_OR, Self::new_or as Op),
                ("==", PRECEDENCE_EQ, Self::new_eq as Op),
                ("!=", PRECEDENCE_EQ, Self::new_neq as Op),
            ] {
                if source.starts_with(operator) && precedence >= min_precedence {
                    source = skip_whitespace(&source[operator.len()..]);
                    let (right, rest) = Self::parse_expr(source, precedence + 1)?;
                    predicate = constructor(predicate, right)?;
                    source = rest;
                    continue 'parse;
                }
            }
            break;
        }

        Ok((predicate, source))
    }

    fn parse_primary(mut source: &str) -> anyhow::Result<(Self, &str)> {
        let next = source.chars().next().context("unexpected end")?;
        if is_identifier_char(next)
            && let Some(index) = child_operator_index(source)
        {
            let (identifier, rest) = source.split_at(index);
            return Ok((Self::Identifier(identifier.to_string().into()), rest));
        }
        match next {
            '(' => {
                source = skip_whitespace(&source[1..]);
                let (predicate, rest) = Self::parse_expr(source, 0)?;
                let stripped = rest.strip_prefix(')').context("expected a ')'")?;
                source = skip_whitespace(stripped);
                Ok((predicate, source))
            }
            '!' => {
                let source = skip_whitespace(&source[1..]);
                let (predicate, source) = Self::parse_expr(source, PRECEDENCE_NOT)?;
                Ok((KeyBindingContextPredicate::Not(Box::new(predicate)), source))
            }
            _ if is_identifier_char(next) => {
                let (identifier, rest) =
                    take_identifier(source, |c| is_identifier_char(c) || is_vim_operator_char(c));
                Ok((Self::Identifier(identifier.into()), rest))
            }
            _ if is_vim_operator_char(next) => {
                let (operator, rest) = source.split_at(1);
                Ok((Self::Identifier(operator.into()), skip_whitespace(rest)))
            }
            _ => anyhow::bail!("unexpected character '{next:?}'"),
        }
    }

    fn new_or(self, other: Self) -> Result<Self> {
        Ok(Self::Or(Box::new(self), Box::new(other)))
    }

    fn new_and(self, other: Self) -> Result<Self> {
        Ok(Self::And(Box::new(self), Box::new(other)))
    }

    fn new_child(self, other: Self) -> Result<Self> {
        Ok(Self::Descendant(Box::new(self), Box::new(other)))
    }

    fn new_eq(self, other: Self) -> Result<Self> {
        if let (Self::Identifier(left), Self::Identifier(right)) = (self, other) {
            Ok(Self::Equal(left, right))
        } else {
            anyhow::bail!("operands of == must be identifiers");
        }
    }

    fn new_neq(self, other: Self) -> Result<Self> {
        if let (Self::Identifier(left), Self::Identifier(right)) = (self, other) {
            Ok(Self::NotEqual(left, right))
        } else {
            anyhow::bail!("operands of != must be identifiers");
        }
    }

    fn fmt_joined(
        &self,
        f: &mut fmt::Formatter<'_>,
        separator: &str,
        operator: LogicalOperator,
        needs_parens: impl Fn(&Self) -> bool + Copy,
    ) -> fmt::Result {
        let mut first = true;
        self.fmt_joined_inner(f, separator, operator, needs_parens, &mut first)
    }

    fn fmt_joined_inner(
        &self,
        f: &mut fmt::Formatter<'_>,
        separator: &str,
        operator: LogicalOperator,
        needs_parens: impl Fn(&Self) -> bool + Copy,
        first: &mut bool,
    ) -> fmt::Result {
        match (operator, self) {
            (LogicalOperator::And, Self::And(left, right))
            | (LogicalOperator::Or, Self::Or(left, right)) => {
                left.fmt_joined_inner(f, separator, operator, needs_parens, first)?;
                right.fmt_joined_inner(f, separator, operator, needs_parens, first)
            }
            (_, node) => {
                if !*first {
                    f.write_str(separator)?;
                }
                *first = false;

                if needs_parens(node) {
                    write!(f, "({node})")
                } else {
                    write!(f, "{node}")
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum LogicalOperator {
    And,
    Or,
}

const PRECEDENCE_CHILD: u32 = 1;
const PRECEDENCE_OR: u32 = 2;
const PRECEDENCE_AND: u32 = 3;
const PRECEDENCE_EQ: u32 = 4;
const PRECEDENCE_NOT: u32 = 5;

fn take_identifier(source: &str, is_valid: impl Fn(char) -> bool) -> (&str, &str) {
    let len = source.find(|c| !is_valid(c)).unwrap_or(source.len());
    let (identifier, rest) = source.split_at(len);
    (identifier, skip_whitespace(rest))
}

fn is_identifier_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '-'
}

fn is_vim_operator_char(c: char) -> bool {
    c == '>' || c == '<' || c == '~' || c == '"' || c == '?'
}

/// Finds a `>` that ends the identifier at the start of `source` because another predicate
/// follows it. Any other `>` is part of a vim operator like `g>`.
fn child_operator_index(source: &str) -> Option<usize> {
    source
        .char_indices()
        .take_while(|&(_, c)| is_identifier_char(c) || is_vim_operator_char(c))
        .find(|&(index, c)| {
            let rest = skip_whitespace(&source[index + c.len_utf8()..]);
            c == '>'
                && !rest.starts_with("!=")
                && rest.starts_with(|c| is_identifier_char(c) || c == '(' || c == '!')
        })
        .map(|(index, _)| index)
}

fn skip_whitespace(source: &str) -> &str {
    let len = source
        .find(|c: char| !c.is_whitespace())
        .unwrap_or(source.len());
    &source[len..]
}

#[cfg(test)]
mod child_operator_tests;

#[cfg(test)]
mod tests {
    use core::slice;

    use super::*;
    use KeyBindingContextPredicate::*;

    #[test]
    fn test_actions_definition() {
        {
            actions!(test_only, [A, B, C, D, E, F, G]);
        }

        {
            actions!(
                test_only,
                [
                    H, I, J, K, L, M, N, // Don't wrap, test the trailing comma
                ]
            );
        }
    }

    #[test]
    fn test_parse_context() {
        let mut expected = KeyContext::default();
        expected.add("baz");
        expected.set("foo", "bar");
        assert_eq!(KeyContext::parse("baz foo=bar").unwrap(), expected);
        assert_eq!(KeyContext::parse("baz foo = bar").unwrap(), expected);
        assert_eq!(
            KeyContext::parse("  baz foo   =   bar baz").unwrap(),
            expected
        );
        assert_eq!(KeyContext::parse(" baz foo = bar").unwrap(), expected);
    }

    #[test]
    fn test_unicode_context_identifiers() {
        let context = KeyContext::parse("窗口\u{2003}режим = полный режим=другой").unwrap();
        let predicate = KeyBindingContextPredicate::parse("窗口 && режим == полный").unwrap();
        assert!(predicate.eval(&[context]));
    }

    #[test]
    fn test_parse_context_rejects_unexpected_characters() {
        for source in [
            "Editor, Pane",
            "Editor && Pane",
            "(Editor)",
            "mode=full;",
            "Editor.main",
            "Editor > Pane",
            "extension=c++",
            "!Editor",
            "= visible",
        ] {
            assert!(
                KeyContext::parse(source).is_err(),
                "{source:?} should not parse"
            );
        }
    }

    #[test]
    fn test_parse_context_rejects_empty_keys_and_values() {
        for source in ["=bar", "=", "foo=", "foo = ", "a = b = c"] {
            assert!(
                KeyContext::parse(source).is_err(),
                "{source:?} should not parse"
            );
        }
    }

    #[test]
    fn test_parse_identifiers() {
        // Identifiers
        assert_eq!(
            KeyBindingContextPredicate::parse("abc12").unwrap(),
            Identifier("abc12".into())
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("_1a").unwrap(),
            Identifier("_1a".into())
        );
    }

    #[test]
    fn test_parse_negations() {
        assert_eq!(
            KeyBindingContextPredicate::parse("!abc").unwrap(),
            Not(Box::new(Identifier("abc".into())))
        );
        assert_eq!(
            KeyBindingContextPredicate::parse(" ! ! abc").unwrap(),
            Not(Box::new(Not(Box::new(Identifier("abc".into())))))
        );
    }

    #[test]
    fn test_parse_equality_operators() {
        assert_eq!(
            KeyBindingContextPredicate::parse("a == b").unwrap(),
            Equal("a".into(), "b".into())
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("c!=d").unwrap(),
            NotEqual("c".into(), "d".into())
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("c == !d")
                .unwrap_err()
                .to_string(),
            "operands of == must be identifiers"
        );
    }

    #[test]
    fn test_parse_boolean_operators() {
        assert_eq!(
            KeyBindingContextPredicate::parse("a || b").unwrap(),
            Or(
                Box::new(Identifier("a".into())),
                Box::new(Identifier("b".into()))
            )
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("a || !b && c").unwrap(),
            Or(
                Box::new(Identifier("a".into())),
                Box::new(And(
                    Box::new(Not(Box::new(Identifier("b".into())))),
                    Box::new(Identifier("c".into()))
                ))
            )
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("a && b || c&&d").unwrap(),
            Or(
                Box::new(And(
                    Box::new(Identifier("a".into())),
                    Box::new(Identifier("b".into()))
                )),
                Box::new(And(
                    Box::new(Identifier("c".into())),
                    Box::new(Identifier("d".into()))
                ))
            )
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("a == b && c || d == e && f").unwrap(),
            Or(
                Box::new(And(
                    Box::new(Equal("a".into(), "b".into())),
                    Box::new(Identifier("c".into()))
                )),
                Box::new(And(
                    Box::new(Equal("d".into(), "e".into())),
                    Box::new(Identifier("f".into()))
                ))
            )
        );
        assert_eq!(
            KeyBindingContextPredicate::parse("a && b && c && d").unwrap(),
            And(
                Box::new(And(
                    Box::new(And(
                        Box::new(Identifier("a".into())),
                        Box::new(Identifier("b".into()))
                    )),
                    Box::new(Identifier("c".into())),
                )),
                Box::new(Identifier("d".into()))
            ),
        );
    }

    #[test]
    fn test_parse_parenthesized_expressions() {
        assert_eq!(
            KeyBindingContextPredicate::parse("a && (b == c || d != e)").unwrap(),
            And(
                Box::new(Identifier("a".into())),
                Box::new(Or(
                    Box::new(Equal("b".into(), "c".into())),
                    Box::new(NotEqual("d".into(), "e".into())),
                )),
            ),
        );
        assert_eq!(
            KeyBindingContextPredicate::parse(" ( a || b ) ").unwrap(),
            Or(
                Box::new(Identifier("a".into())),
                Box::new(Identifier("b".into())),
            )
        );
    }

    #[test]
    fn test_is_superset() {
        assert_is_superset("editor", "editor", true);
        assert_is_superset("editor", "workspace", false);

        assert_is_superset("editor", "editor && vim_mode", true);
        assert_is_superset("editor", "mode == full && editor", true);
        assert_is_superset("editor && mode == full", "editor", false);

        assert_is_superset("editor", "something > editor", true);
        assert_is_superset("editor", "editor > menu", false);
        assert_is_superset("!editor", "workspace > !editor", false);
        assert_is_superset("!editor", "workspace && !editor", true);

        assert_is_superset("foo || bar || baz", "bar", true);
        assert_is_superset("foo || bar || baz", "quux", false);

        assert_is_superset("foo || bar", "bar || foo", true);
        assert_is_superset("foo || bar || baz", "baz || foo", true);
        assert_is_superset("foo || bar", "foo || baz", false);
        assert_is_superset("foo || bar", "(foo || bar) && baz", true);
        assert_is_superset("foo && bar", "bar && foo", true);
        assert_is_superset("foo && bar", "bar && baz && foo", true);
        assert_is_superset("foo && bar", "bar && baz", false);

        assert_is_superset("pane > editor", "pane > editor && mode == full", true);
        assert_is_superset("pane > editor", "pane && split > editor", true);
        assert_is_superset("pane > !editor", "pane > !editor && menu", true);
        assert_is_superset("pane > editor", "dock > editor && mode == full", false);
        assert_is_superset("pane > editor && menu", "pane > editor", false);

        assert_is_superset("mode", "mode == full", true);
        assert_is_superset("full", "mode == full", false);
        assert_is_superset("mode == full", "mode", false);
        assert_is_superset("mode != full", "mode == partial", true);
        assert_is_superset("mode != full", "mode == full", false);
        assert_is_superset("mode != full", "size == partial", false);

        #[track_caller]
        fn assert_is_superset(a: &str, b: &str, result: bool) {
            let a = KeyBindingContextPredicate::parse(a).unwrap();
            let b = KeyBindingContextPredicate::parse(b).unwrap();
            assert_eq!(a.is_superset(&b), result, "({a:?}).is_superset({b:?})");
        }
    }

    #[test]
    fn test_is_superset_descendant_chains() {
        for (a, b, expected) in [
            ("workspace > editor", "workspace > pane > editor", true),
            ("workspace > editor", "workspace > (pane > editor)", true),
            (
                "workspace > pane > editor",
                "workspace > (pane > editor)",
                true,
            ),
            (
                "workspace > (pane > editor)",
                "workspace > pane > editor",
                true,
            ),
            (
                "workspace > editor",
                "workspace > pane > tab > editor",
                true,
            ),
            (
                "workspace > tab > editor",
                "workspace > pane > tab > editor",
                true,
            ),
            (
                "workspace > editor",
                "workspace > pane > editor && mode == full",
                true,
            ),
            (
                "workspace > pane > !editor",
                "workspace > dock > pane > !editor",
                true,
            ),
            (
                "workspace > pane > !editor",
                "workspace > pane > pane > !editor",
                true,
            ),
            ("!modal > editor", "!modal > !modal > editor", true),
            ("workspace > !editor", "workspace > pane > !editor", false),
            ("!modal > editor", "workspace > !modal > editor", false),
            (
                "workspace > !modal > editor",
                "workspace > dock > !modal > editor",
                false,
            ),
            ("workspace > pane", "workspace > pane > editor", false),
        ] {
            let a = KeyBindingContextPredicate::parse(a).unwrap();
            let b = KeyBindingContextPredicate::parse(b).unwrap();
            assert_eq!(a.is_superset(&b), expected, "({a}).is_superset({b})");
        }
    }

    #[test]
    fn test_child_operator() {
        let predicate = KeyBindingContextPredicate::parse("parent > child").unwrap();

        let parent_context = KeyContext::try_from("parent").unwrap();
        let child_context = KeyContext::try_from("child").unwrap();

        let contexts = vec![parent_context.clone(), child_context.clone()];
        assert!(predicate.eval(&contexts));

        let grandparent_context = KeyContext::try_from("grandparent").unwrap();

        let contexts = vec![
            grandparent_context,
            parent_context.clone(),
            child_context.clone(),
        ];
        assert!(predicate.eval(&contexts));

        let other_context = KeyContext::try_from("other").unwrap();

        let contexts = vec![other_context.clone(), child_context.clone()];
        assert!(!predicate.eval(&contexts));

        let contexts = vec![parent_context.clone(), other_context, child_context.clone()];
        assert!(predicate.eval(&contexts));

        assert!(!predicate.eval(&[]));
        assert!(!predicate.eval(slice::from_ref(&child_context)));
        assert!(!predicate.eval(&[parent_context]));

        let zany_predicate = KeyBindingContextPredicate::parse("child > child").unwrap();
        assert!(!zany_predicate.eval(slice::from_ref(&child_context)));
        assert!(zany_predicate.eval(&[child_context.clone(), child_context]));
    }

    #[test]
    fn test_not_operator() {
        let not_predicate = KeyBindingContextPredicate::parse("!editor").unwrap();
        let editor_context = KeyContext::try_from("editor").unwrap();
        let workspace_context = KeyContext::try_from("workspace").unwrap();
        let parent_context = KeyContext::try_from("parent").unwrap();
        let child_context = KeyContext::try_from("child").unwrap();

        assert!(not_predicate.eval(slice::from_ref(&workspace_context)));
        assert!(!not_predicate.eval(slice::from_ref(&editor_context)));
        assert!(!not_predicate.eval(&[editor_context.clone(), workspace_context.clone()]));
        assert!(!not_predicate.eval(&[workspace_context.clone(), editor_context.clone()]));

        let complex_not = KeyBindingContextPredicate::parse("!editor && workspace").unwrap();
        assert!(complex_not.eval(slice::from_ref(&workspace_context)));
        assert!(!complex_not.eval(&[editor_context.clone(), workspace_context.clone()]));

        let not_mode_predicate = KeyBindingContextPredicate::parse("!(mode == full)").unwrap();
        let mut mode_context = KeyContext::default();
        mode_context.set("mode", "full");
        assert!(!not_mode_predicate.eval(&[mode_context.clone()]));

        let mut other_mode_context = KeyContext::default();
        other_mode_context.set("mode", "partial");
        assert!(not_mode_predicate.eval(&[other_mode_context]));

        let not_descendant = KeyBindingContextPredicate::parse("!(parent > child)").unwrap();
        assert!(not_descendant.eval(slice::from_ref(&parent_context)));
        assert!(not_descendant.eval(slice::from_ref(&child_context)));
        assert!(!not_descendant.eval(&[parent_context.clone(), child_context.clone()]));

        let not_descendant = KeyBindingContextPredicate::parse("parent > !child").unwrap();
        assert!(!not_descendant.eval(slice::from_ref(&parent_context)));
        assert!(!not_descendant.eval(slice::from_ref(&child_context)));
        assert!(!not_descendant.eval(&[parent_context, child_context]));

        let double_not = KeyBindingContextPredicate::parse("!!editor").unwrap();
        assert!(double_not.eval(slice::from_ref(&editor_context)));
        assert!(!double_not.eval(slice::from_ref(&workspace_context)));

        // Test complex descendant cases
        let workspace_context = KeyContext::try_from("Workspace").unwrap();
        let pane_context = KeyContext::try_from("Pane").unwrap();
        let editor_context = KeyContext::try_from("Editor").unwrap();

        // Workspace > Pane > Editor
        let workspace_pane_editor = vec![
            workspace_context.clone(),
            pane_context.clone(),
            editor_context.clone(),
        ];

        // Pane > (Pane > Editor) - should not match
        let pane_pane_editor = KeyBindingContextPredicate::parse("Pane > (Pane > Editor)").unwrap();
        assert!(!pane_pane_editor.eval(&workspace_pane_editor));

        let workspace_pane_editor_predicate =
            KeyBindingContextPredicate::parse("Workspace > Pane > Editor").unwrap();
        assert!(workspace_pane_editor_predicate.eval(&workspace_pane_editor));

        // (Pane > Pane) > Editor - should not match
        let pane_pane_then_editor =
            KeyBindingContextPredicate::parse("(Pane > Pane) > Editor").unwrap();
        assert!(!pane_pane_then_editor.eval(&workspace_pane_editor));

        // Pane > !Workspace - should match
        let pane_not_workspace = KeyBindingContextPredicate::parse("Pane > !Workspace").unwrap();
        assert!(pane_not_workspace.eval(&[pane_context.clone(), editor_context.clone()]));
        assert!(!pane_not_workspace.eval(&[pane_context.clone(), workspace_context.clone()]));

        // !Workspace - shouldn't match when Workspace is in the context
        let not_workspace = KeyBindingContextPredicate::parse("!Workspace").unwrap();
        assert!(!not_workspace.eval(slice::from_ref(&workspace_context)));
        assert!(not_workspace.eval(slice::from_ref(&pane_context)));
        assert!(not_workspace.eval(slice::from_ref(&editor_context)));
        assert!(!not_workspace.eval(&workspace_pane_editor));
    }

    #[test]
    fn test_negations_hold_without_key_contexts() {
        for (source, expected) in [
            ("!Editor", Some(0)),
            ("mode != full", Some(0)),
            ("!Editor && !Terminal", Some(0)),
            ("!(Workspace > Editor)", Some(0)),
            ("Editor", None),
            ("mode == full", None),
            ("!!Editor", None),
            ("Workspace > !Editor", None),
        ] {
            let predicate = KeyBindingContextPredicate::parse(source).unwrap();
            assert_eq!(predicate.depth_of(&[]), expected, "{source}");
            assert_eq!(predicate.eval(&[]), expected.is_some(), "{source}");
        }
    }

    #[test]
    fn conjunctions_check_both_predicates_at_the_same_depth() {
        let contexts = [
            "Workspace",
            "Editor mode = browse",
            "Editor mode = rename",
            "Menu mode = browse",
        ]
        .map(|context| KeyContext::parse(context).unwrap());
        for (source, expected) in [
            ("Editor", Some(3)),
            ("Editor && mode == browse", Some(2)),
            ("Editor && mode != rename", Some(2)),
            ("Editor && missing != browse", Some(3)),
            ("mode == rename && Editor", Some(3)),
            ("Editor && !Menu", None),
            ("Editor && (Workspace > Editor)", Some(3)),
            ("Editor && Menu", None),
        ] {
            let predicate = KeyBindingContextPredicate::parse(source).unwrap();
            assert_eq!(predicate.depth_of(&contexts), expected, "{source}");
        }
    }

    #[test]
    fn top_level_negation_matches_at_the_deepest_context_or_nowhere() {
        let contexts = ["Workspace", "Pane", "Editor mode = browse"]
            .map(|context| KeyContext::parse(context).unwrap());
        for (source, expected) in [
            ("!TextInput", Some(3)),
            ("!Workspace", None),
            ("!Editor", None),
            ("!!Pane", Some(3)),
            ("!(Workspace > Pane)", None),
            ("!(Pane > Workspace)", Some(3)),
            ("!(Editor && mode == browse)", None),
        ] {
            let predicate = KeyBindingContextPredicate::parse(source).unwrap();
            assert_eq!(predicate.depth_of(&contexts), expected, "{source}");
        }
    }

    #[test]
    fn test_negated_child_sees_contexts_below_the_match() {
        let contexts = ["Workspace", "Pane", "Toolbar", "Editor"]
            .map(|context| KeyContext::parse(context).unwrap());
        let depth_of = |predicate, contexts| {
            KeyBindingContextPredicate::parse(predicate)
                .unwrap()
                .depth_of(contexts)
        };

        assert_eq!(depth_of("Pane > !Editor", &contexts), None);
        assert_eq!(depth_of("Pane > (Toolbar && !Editor)", &contexts), None);
        assert_eq!(depth_of("Pane > !Editor", &contexts[..3]), Some(3));
        assert_eq!(depth_of("Pane > !Workspace", &contexts), Some(4));
    }

    // MARK: - Display

    #[test]
    fn test_context_display() {
        fn ident(s: &str) -> Box<KeyBindingContextPredicate> {
            Box::new(Identifier(SharedString::new(s)))
        }
        fn eq(a: &str, b: &str) -> Box<KeyBindingContextPredicate> {
            Box::new(Equal(SharedString::new(a), SharedString::new(b)))
        }
        fn not_eq(a: &str, b: &str) -> Box<KeyBindingContextPredicate> {
            Box::new(NotEqual(SharedString::new(a), SharedString::new(b)))
        }
        fn and(
            a: Box<KeyBindingContextPredicate>,
            b: Box<KeyBindingContextPredicate>,
        ) -> Box<KeyBindingContextPredicate> {
            Box::new(And(a, b))
        }
        fn or(
            a: Box<KeyBindingContextPredicate>,
            b: Box<KeyBindingContextPredicate>,
        ) -> Box<KeyBindingContextPredicate> {
            Box::new(Or(a, b))
        }
        fn descendant(
            a: Box<KeyBindingContextPredicate>,
            b: Box<KeyBindingContextPredicate>,
        ) -> Box<KeyBindingContextPredicate> {
            Box::new(Descendant(a, b))
        }
        fn not(a: Box<KeyBindingContextPredicate>) -> Box<KeyBindingContextPredicate> {
            Box::new(Not(a))
        }

        let test_cases = [
            (ident("a"), "a"),
            (eq("a", "b"), "a == b"),
            (not_eq("a", "b"), "a != b"),
            (descendant(ident("a"), ident("b")), "a > b"),
            (not(ident("a")), "!a"),
            (not_eq("a", "b"), "a != b"),
            (descendant(ident("a"), ident("b")), "a > b"),
            (not(and(ident("a"), ident("b"))), "!(a && b)"),
            (not(or(ident("a"), ident("b"))), "!(a || b)"),
            (and(ident("a"), ident("b")), "a && b"),
            (and(and(ident("a"), ident("b")), ident("c")), "a && b && c"),
            (or(ident("a"), ident("b")), "a || b"),
            (or(or(ident("a"), ident("b")), ident("c")), "a || b || c"),
            (or(ident("a"), and(ident("b"), ident("c"))), "a || (b && c)"),
            (
                and(
                    and(
                        and(ident("a"), eq("b", "c")),
                        not(descendant(ident("d"), ident("e"))),
                    ),
                    eq("f", "g"),
                ),
                "a && b == c && !(d > e) && f == g",
            ),
            (
                and(and(ident("a"), or(ident("b"), ident("c"))), ident("d")),
                "a && (b || c) && d",
            ),
            (
                or(or(ident("a"), and(ident("b"), ident("c"))), ident("d")),
                "a || (b && c) || d",
            ),
            (
                and(descendant(ident("a"), ident("b")), ident("c")),
                "(a > b) && c",
            ),
            (
                and(ident("a"), descendant(ident("b"), ident("c"))),
                "a && (b > c)",
            ),
            (
                or(descendant(ident("a"), ident("b")), ident("c")),
                "(a > b) || c",
            ),
            (
                or(ident("a"), descendant(ident("b"), ident("c"))),
                "a || (b > c)",
            ),
            (
                descendant(descendant(ident("a"), ident("b")), ident("c")),
                "a > b > c",
            ),
            (
                descendant(ident("a"), descendant(ident("b"), ident("c"))),
                "a > (b > c)",
            ),
        ];

        for (predicate, expected) in test_cases {
            let actual = predicate.to_string();
            assert_eq!(actual, expected);
            let parsed = KeyBindingContextPredicate::parse(&actual).unwrap();
            assert_eq!(parsed, *predicate);
        }
    }
}
