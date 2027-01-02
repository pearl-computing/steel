//! Zero-runtime-overhead static contract and arity scrutinizer for Steel ASTs.
//!
//! Operates purely on parsed [`ExprKind`] trees without invoking the VM or emitting
//! bytecode. Supports:
//! - Arity checking on user-defined functions (`define`, `lambda`, `define/contract`)
//!   and core builtins (including optional and variadic/rest parameters).
//! - Contract extraction and call-site/return-type verification for `define/contract`
//!   and `contract/out` (`->/c`, `or/c`, `listof`, and flat predicates).
//! - Flow-sensitive occurrence typing (type narrowing) through `if`, `cond`, `and`,
//!   `or`, `not`, `when`, and `unless` on core type predicates (`string?`, `int?`,
//!   `bool?`, `hash?`, `list?`, `null?`, `pair?`, etc.).
//! - Gradual typing via [`TypeInfo::Unknown`] and [`TypeInfo::Any`] so untyped or
//!   dynamic Scheme code produces zero noisy false positives.

use alloc::{
    boxed::Box,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use core::fmt;

use rustc_hash::{FxHashMap, FxHashSet};
use steel_parser::tokens::{NumberLiteral, RealLiteral};

use crate::parser::{
    ast::{Atom, Begin, Define, ExprKind, If, LambdaFunction, Let, List, Quote, Set},
    parser::{lower_entire_ast, lower_macro_and_require_definitions, Parser, SourceId},
    span::Span,
    tokens::TokenType,
};

/// Severity level for a static scrutiny diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScrutinySeverity {
    Error,
    Warning,
    Info,
}

/// A single static diagnostic emitted by [`Scrutinizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrutinyDiagnostic {
    pub severity: ScrutinySeverity,
    pub code: &'static str,
    pub message: String,
    pub span: Span,
}

/// Static representation of a function contract (`->/c`) or callable signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticContract {
    /// Required positional parameter types.
    pub params: Vec<TypeInfo>,
    /// Optional positional parameter types (used by builtins with optional args).
    pub optional_params: Vec<TypeInfo>,
    /// Optional variadic rest element type (`Some(T)` means 0 or more extra args of type `T`).
    pub rest: Option<Box<TypeInfo>>,
    /// Return type.
    pub ret: Box<TypeInfo>,
}

impl StaticContract {
    /// Creates a fixed-arity function contract.
    pub fn fixed(params: Vec<TypeInfo>, ret: TypeInfo) -> Self {
        Self {
            params,
            optional_params: Vec::new(),
            rest: None,
            ret: Box::new(ret),
        }
    }

    /// Creates a function contract with required and optional positional parameters.
    pub fn with_optional(
        params: Vec<TypeInfo>,
        optional_params: Vec<TypeInfo>,
        ret: TypeInfo,
    ) -> Self {
        Self {
            params,
            optional_params,
            rest: None,
            ret: Box::new(ret),
        }
    }

    /// Creates a variadic function contract accepting `params.len()` or more arguments.
    pub fn variadic(params: Vec<TypeInfo>, rest: TypeInfo, ret: TypeInfo) -> Self {
        Self {
            params,
            optional_params: Vec::new(),
            rest: Some(Box::new(rest)),
            ret: Box::new(ret),
        }
    }

    /// Minimum number of arguments accepted by this contract.
    pub fn min_arity(&self) -> usize {
        self.params.len()
    }

    /// Maximum number of arguments accepted by this contract (`None` if variadic).
    pub fn max_arity(&self) -> Option<usize> {
        if self.rest.is_some() {
            None
        } else {
            Some(self.params.len() + self.optional_params.len())
        }
    }

    /// Returns whether `arg_count` satisfies this contract's arity.
    pub fn accepts_arity(&self, arg_count: usize) -> bool {
        arg_count >= self.min_arity() && self.max_arity().is_none_or(|max| arg_count <= max)
    }

    /// Returns the expected parameter type at 0-based argument index `idx`, if any.
    pub fn param_type_at(&self, idx: usize) -> Option<&TypeInfo> {
        if idx < self.params.len() {
            Some(&self.params[idx])
        } else if idx < self.params.len() + self.optional_params.len() {
            Some(&self.optional_params[idx - self.params.len()])
        } else {
            self.rest.as_deref()
        }
    }

    /// Parses a `(->/c ...)` or `(-> ...)` contract expression into a [`StaticContract`].
    pub fn parse(expr: &ExprKind) -> Option<Self> {
        let list = match expr {
            ExprKind::List(list) => list,
            _ => return None,
        };
        let head = list.args.first().and_then(ident_name)?;
        if head != "->/c" && head != "->" {
            return None;
        }
        if list.args.len() < 2 {
            return None;
        }

        let body = &list.args[1..];
        let (ret_expr, param_exprs) = body.split_last()?;
        let ret = TypeInfo::from_contract_expr(ret_expr);

        let mut params = Vec::new();
        let mut rest = None;
        let mut i = 0;
        while i < param_exprs.len() {
            let ty = TypeInfo::from_contract_expr(&param_exprs[i]);
            if i + 1 < param_exprs.len() && is_ellipses(&param_exprs[i + 1]) {
                rest = Some(Box::new(ty));
                i += 2;
            } else {
                params.push(ty);
                i += 1;
            }
        }

        Some(Self {
            params,
            optional_params: Vec::new(),
            rest,
            ret: Box::new(ret),
        })
    }
}

impl fmt::Display for StaticContract {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(->/c")?;
        for p in &self.params {
            write!(f, " {p}")?;
        }
        for opt in &self.optional_params {
            write!(f, " [{opt}]")?;
        }
        if let Some(rest) = &self.rest {
            write!(f, " {rest} ...")?;
        }
        write!(f, " {})", self.ret)
    }
}

/// Static type representation used during gradual scrutiny and occurrence narrowing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeInfo {
    Int,
    Float,
    Number,
    String,
    Bool,
    Hash,
    List(Box<TypeInfo>),
    Pair(Box<TypeInfo>, Box<TypeInfo>),
    Null,
    Symbol,
    Char,
    Vector,
    Void,
    Function(Box<StaticContract>),
    Union(Vec<TypeInfo>),
    Any,
    Unknown,
}

impl TypeInfo {
    /// Parses a Steel contract expression (`string?`, `(or/c ...)`, `(listof ...)`,
    /// `(->/c ...)`, `any/c`, etc.) into a [`TypeInfo`].
    pub fn from_contract_expr(expr: &ExprKind) -> Self {
        match expr {
            ExprKind::Atom(atom) => match &atom.syn.ty {
                TokenType::Identifier(ident) => Self::from_predicate_name(ident.resolve()),
                _ => TypeInfo::Unknown,
            },
            ExprKind::List(list) => {
                let Some(head) = list.args.first().and_then(ident_name) else {
                    return TypeInfo::Unknown;
                };
                match head {
                    "->/c" | "->" => StaticContract::parse(expr)
                        .map(|c| TypeInfo::Function(Box::new(c)))
                        .unwrap_or(TypeInfo::Unknown),
                    "or/c" => {
                        if list.args.len() <= 1 {
                            return TypeInfo::Any;
                        }
                        let mut acc: Option<TypeInfo> = None;
                        for arg in &list.args[1..] {
                            let member = Self::from_contract_expr(arg);
                            acc = Some(match acc {
                                None => member,
                                Some(prev) => TypeInfo::union(prev, member),
                            });
                        }
                        acc.unwrap_or(TypeInfo::Any)
                    }
                    "listof" | "list-of" => {
                        let elem = list
                            .args
                            .get(1)
                            .map(Self::from_contract_expr)
                            .unwrap_or(TypeInfo::Any);
                        TypeInfo::List(Box::new(elem))
                    }
                    _ => TypeInfo::Unknown,
                }
            }
            _ => TypeInfo::Unknown,
        }
    }

    /// Maps a flat predicate name (e.g. `string?`, `int?`, `any/c`) to its [`TypeInfo`].
    pub fn from_predicate_name(name: &str) -> Self {
        match name {
            "string?" => TypeInfo::String,
            "int?" | "integer?" | "exact-integer?" => TypeInfo::Int,
            "float?" | "inexact?" => TypeInfo::Float,
            "number?" | "real?" => TypeInfo::Number,
            "bool?" | "boolean?" => TypeInfo::Bool,
            "hash?" | "hash-table?" => TypeInfo::Hash,
            "list?" => TypeInfo::List(Box::new(TypeInfo::Any)),
            "null?" | "empty?" => TypeInfo::Null,
            "pair?" => TypeInfo::Pair(Box::new(TypeInfo::Any), Box::new(TypeInfo::Any)),
            "symbol?" => TypeInfo::Symbol,
            "char?" => TypeInfo::Char,
            "vector?" => TypeInfo::Vector,
            "void?" => TypeInfo::Void,
            "procedure?" | "function?" => TypeInfo::Function(Box::new(StaticContract::variadic(
                Vec::new(),
                TypeInfo::Any,
                TypeInfo::Any,
            ))),
            "any/c" => TypeInfo::Any,
            _ => TypeInfo::Unknown,
        }
    }

    /// Forms the normalized union of two types.
    pub fn union(a: TypeInfo, b: TypeInfo) -> TypeInfo {
        if a == b {
            return a;
        }
        if matches!(a, TypeInfo::Unknown) || matches!(b, TypeInfo::Unknown) {
            return TypeInfo::Unknown;
        }
        if matches!(a, TypeInfo::Any) || matches!(b, TypeInfo::Any) {
            return TypeInfo::Any;
        }

        let mut members = Vec::new();
        let mut push_unique = |ty: TypeInfo| {
            if !members.contains(&ty) {
                members.push(ty);
            }
        };

        match a {
            TypeInfo::Union(xs) => {
                for x in xs {
                    push_unique(x);
                }
            }
            other => push_unique(other),
        }
        match b {
            TypeInfo::Union(xs) => {
                for x in xs {
                    push_unique(x);
                }
            }
            other => push_unique(other),
        }

        if members.len() == 1 {
            members.pop().unwrap()
        } else {
            TypeInfo::Union(members)
        }
    }

    /// Checks whether a value of type `self` is statically compatible with `expected`.
    ///
    /// Gradual types (`Unknown` and `Any`) are always compatible with any type to
    /// guarantee zero false-positive diagnostics on untyped or dynamic code.
    pub fn is_compatible_with(&self, expected: &TypeInfo) -> bool {
        if matches!(self, TypeInfo::Unknown | TypeInfo::Any)
            || matches!(expected, TypeInfo::Unknown | TypeInfo::Any)
        {
            return true;
        }
        if self == expected {
            return true;
        }

        // A union actual value is compatible only if *every* possible member is compatible.
        if let TypeInfo::Union(members) = self {
            return members.iter().all(|m| m.is_compatible_with(expected));
        }

        // A non-union actual value is compatible with a union expected type if *any* member matches.
        if let TypeInfo::Union(expected_members) = expected {
            return expected_members.iter().any(|e| self.is_compatible_with(e));
        }

        match (self, expected) {
            // Numeric hierarchy: Int and Float are subtypes of Number; Number is gradually
            // compatible with Int/Float, while Int and Float remain mutually incompatible.
            (TypeInfo::Int | TypeInfo::Float, TypeInfo::Number)
            | (TypeInfo::Number, TypeInfo::Int | TypeInfo::Float) => true,

            // Empty list satisfies any list type.
            (TypeInfo::Null, TypeInfo::List(_)) => true,

            (TypeInfo::List(a), TypeInfo::List(b)) => a.is_compatible_with(b),

            (TypeInfo::Pair(a, d), TypeInfo::List(elem)) => {
                a.is_compatible_with(elem) && d.is_compatible_with(&TypeInfo::List(elem.clone()))
            }

            (TypeInfo::Pair(a1, d1), TypeInfo::Pair(a2, d2)) => {
                a1.is_compatible_with(a2) && d1.is_compatible_with(d2)
            }

            // A general List may be non-empty; allow passing List to Pair gradually
            // (while Null -> Pair is still rejected).
            (TypeInfo::List(elem), TypeInfo::Pair(a, _)) => elem.is_compatible_with(a),

            (TypeInfo::Function(actual_fn), TypeInfo::Function(expected_fn)) => {
                // Generic `procedure?` contract `(->/c any/c ... any/c)` matches any function.
                if expected_fn.params.is_empty()
                    && expected_fn.optional_params.is_empty()
                    && matches!(
                        expected_fn.rest.as_deref(),
                        Some(TypeInfo::Any | TypeInfo::Unknown)
                    )
                    && matches!(expected_fn.ret.as_ref(), TypeInfo::Any | TypeInfo::Unknown)
                {
                    return true;
                }
                if actual_fn.min_arity() > expected_fn.min_arity() {
                    return false;
                }
                if let Some(actual_max) = actual_fn.max_arity() {
                    if let Some(expected_max) = expected_fn.max_arity() {
                        if actual_max < expected_max {
                            return false;
                        }
                    }
                }
                actual_fn.ret.is_compatible_with(&expected_fn.ret)
            }

            _ => false,
        }
    }

    /// Returns whether `self` is a union type where at least one member is compatible
    /// with `expected` (an overlapping / partially-compatible union).
    pub fn is_partially_compatible_union(&self, expected: &TypeInfo) -> bool {
        match self {
            TypeInfo::Union(members) => members.iter().any(|m| {
                m.is_compatible_with(expected) || m.is_partially_compatible_union(expected)
            }),
            _ => false,
        }
    }

    /// Removes `excluded` from `self` for negative occurrence narrowing (e.g. the `else`
    /// branch of `(if (string? x) ... ...)`).
    pub fn subtract(&self, excluded: &TypeInfo) -> TypeInfo {
        match self {
            TypeInfo::Union(members) => {
                let remaining: Vec<TypeInfo> = members
                    .iter()
                    .filter(|m| !m.is_covered_by(excluded))
                    .cloned()
                    .collect();
                match remaining.len() {
                    0 => TypeInfo::Unknown,
                    1 => remaining.into_iter().next().unwrap(),
                    _ => TypeInfo::Union(remaining),
                }
            }
            TypeInfo::Number => match excluded {
                TypeInfo::Int => TypeInfo::Float,
                TypeInfo::Float => TypeInfo::Int,
                _ => self.clone(),
            },
            _ => self.clone(),
        }
    }

    /// Narrows `self` positively given that a predicate for `target` succeeded.
    pub fn narrow_to(&self, target: &TypeInfo) -> TypeInfo {
        match self {
            TypeInfo::Unknown | TypeInfo::Any => target.clone(),
            TypeInfo::Union(members) => {
                let kept: Vec<TypeInfo> = members
                    .iter()
                    .filter(|m| m.is_compatible_with(target))
                    .cloned()
                    .collect();
                match kept.len() {
                    0 => target.clone(),
                    1 => kept.into_iter().next().unwrap(),
                    _ => TypeInfo::Union(kept),
                }
            }
            _ => {
                // Keep more specific element/pair types if already known (e.g. List(Int) narrowed by list?).
                if self.is_covered_by(target) {
                    self.clone()
                } else {
                    target.clone()
                }
            }
        }
    }

    fn is_covered_by(&self, target: &TypeInfo) -> bool {
        if self == target {
            return true;
        }
        match (self, target) {
            (TypeInfo::Int | TypeInfo::Float, TypeInfo::Number) => true,
            (TypeInfo::Null, TypeInfo::List(_)) => true,
            (TypeInfo::List(_), TypeInfo::List(t))
                if matches!(t.as_ref(), TypeInfo::Any | TypeInfo::Unknown) =>
            {
                true
            }
            (TypeInfo::Pair(_, _), TypeInfo::Pair(a, d))
                if matches!(a.as_ref(), TypeInfo::Any | TypeInfo::Unknown)
                    && matches!(d.as_ref(), TypeInfo::Any | TypeInfo::Unknown) =>
            {
                true
            }
            (TypeInfo::Function(_), TypeInfo::Function(c))
                if c.params.is_empty()
                    && c.optional_params.is_empty()
                    && matches!(c.rest.as_deref(), Some(TypeInfo::Any | TypeInfo::Unknown)) =>
            {
                true
            }
            (_, TypeInfo::Union(members)) => members.iter().any(|m| self.is_covered_by(m)),
            _ => false,
        }
    }
}

impl fmt::Display for TypeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeInfo::Int => write!(f, "int?"),
            TypeInfo::Float => write!(f, "float?"),
            TypeInfo::Number => write!(f, "number?"),
            TypeInfo::String => write!(f, "string?"),
            TypeInfo::Bool => write!(f, "bool?"),
            TypeInfo::Hash => write!(f, "hash?"),
            TypeInfo::List(elem) => match elem.as_ref() {
                TypeInfo::Any | TypeInfo::Unknown => write!(f, "list?"),
                other => write!(f, "(listof {other})"),
            },
            TypeInfo::Pair(a, d) => match (a.as_ref(), d.as_ref()) {
                (TypeInfo::Any | TypeInfo::Unknown, TypeInfo::Any | TypeInfo::Unknown) => {
                    write!(f, "pair?")
                }
                _ => write!(f, "(cons/c {a} {d})"),
            },
            TypeInfo::Null => write!(f, "null?"),
            TypeInfo::Symbol => write!(f, "symbol?"),
            TypeInfo::Char => write!(f, "char?"),
            TypeInfo::Vector => write!(f, "vector?"),
            TypeInfo::Void => write!(f, "void?"),
            TypeInfo::Function(contract) => write!(f, "{contract}"),
            TypeInfo::Union(members) => {
                write!(f, "(or/c")?;
                for m in members {
                    write!(f, " {m}")?;
                }
                write!(f, ")")
            }
            TypeInfo::Any => write!(f, "any/c"),
            TypeInfo::Unknown => write!(f, "unknown"),
        }
    }
}

#[derive(Debug, Clone)]
enum NarrowOp {
    Is(TypeInfo),
    IsNot(TypeInfo),
}

#[derive(Debug, Clone, Default)]
struct BranchNarrowing {
    when_true: Vec<(String, NarrowOp)>,
    when_false: Vec<(String, NarrowOp)>,
}

impl BranchNarrowing {
    fn negated(self) -> Self {
        Self {
            when_true: self.when_false,
            when_false: self.when_true,
        }
    }
}

/// Static contract, arity, and occurrence-typing scrutinizer for Steel ASTs.
#[derive(Debug)]
pub struct Scrutinizer {
    builtins: FxHashMap<&'static str, StaticContract>,
    macros: FxHashSet<String>,
    mutated_vars: FxHashSet<String>,
    scopes: Vec<FxHashMap<String, TypeInfo>>,
    diagnostics: Vec<ScrutinyDiagnostic>,
}

impl Default for Scrutinizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Scrutinizer {
    /// Creates a new [`Scrutinizer`] pre-populated with core Steel builtin signatures.
    pub fn new() -> Self {
        Self {
            builtins: default_builtins(),
            macros: FxHashSet::default(),
            mutated_vars: FxHashSet::default(),
            scopes: vec![FxHashMap::default()],
            diagnostics: Vec::new(),
        }
    }

    /// Returns all diagnostics collected so far.
    pub fn diagnostics(&self) -> &[ScrutinyDiagnostic] {
        &self.diagnostics
    }

    /// Consumes the scrutinizer and returns all collected diagnostics.
    pub fn into_diagnostics(self) -> Vec<ScrutinyDiagnostic> {
        self.diagnostics
    }

    /// Scrutinizes a sequence of top-level parsed expressions.
    pub fn scrutinize_exprs(&mut self, exprs: &[ExprKind]) {
        // Pass 1: Pre-collect top-level contracts (`contract/out`, `define/contract`),
        // macro definitions (`define-syntax`, `define-syntax-rule`), mutated variable
        // targets (`set!`), and function arities (`define`) so forward references and
        // `provide` before `define` are resolved accurately.
        for expr in exprs {
            self.prescan_top_level(expr);
            self.collect_mutated_vars(expr);
        }

        // Pass 2: Full static analysis of every top-level expression.
        for expr in exprs {
            self.check_expr(expr);
        }
    }

    fn collect_mutated_vars(&mut self, expr: &ExprKind) {
        match expr {
            ExprKind::Set(set) => {
                if let Some(name) = ident_name(&set.variable) {
                    self.mutated_vars.insert(name.to_string());
                }
                self.collect_mutated_vars(&set.expr);
            }
            ExprKind::Define(def) => self.collect_mutated_vars(&def.body),
            ExprKind::LambdaFunction(lambda) => self.collect_mutated_vars(&lambda.body),
            ExprKind::If(if_expr) => {
                self.collect_mutated_vars(&if_expr.test_expr);
                self.collect_mutated_vars(&if_expr.then_expr);
                self.collect_mutated_vars(&if_expr.else_expr);
            }
            ExprKind::Let(let_expr) => {
                for (_, rhs) in &let_expr.bindings {
                    self.collect_mutated_vars(rhs);
                }
                self.collect_mutated_vars(&let_expr.body_expr);
            }
            ExprKind::Begin(begin) => {
                for sub in &begin.exprs {
                    self.collect_mutated_vars(sub);
                }
            }
            ExprKind::Return(ret) => self.collect_mutated_vars(&ret.expr),
            ExprKind::Vector(v) => {
                for arg in &v.args {
                    self.collect_mutated_vars(arg);
                }
            }
            ExprKind::List(list) => {
                for arg in &list.args {
                    self.collect_mutated_vars(arg);
                }
            }
            ExprKind::Atom(_)
            | ExprKind::Quote(_)
            | ExprKind::Macro(_)
            | ExprKind::SyntaxRules(_)
            | ExprKind::Require(_) => {}
        }
    }

    fn prescan_top_level(&mut self, expr: &ExprKind) {
        match expr {
            ExprKind::Macro(m) => {
                if let Some(name) = ident_name(&m.name) {
                    self.macros.insert(name.to_string());
                }
            }
            ExprKind::Define(def) => {
                if let Some(name) = ident_name(&def.name) {
                    // Do not overwrite an explicit contract already registered via `contract/out`.
                    if self.lookup_current_scope(name).is_some() {
                        return;
                    }
                    if let ExprKind::LambdaFunction(lambda) = &def.body {
                        self.define_var(
                            name.to_string(),
                            TypeInfo::Function(Box::new(lambda_untyped_contract(lambda))),
                        );
                    }
                }
            }
            ExprKind::Begin(begin) => {
                for sub in &begin.exprs {
                    self.prescan_top_level(sub);
                }
            }
            ExprKind::List(list) => {
                let Some(head) = list.args.first().and_then(ident_name) else {
                    return;
                };
                match head {
                    "provide" => {
                        for item in &list.args[1..] {
                            self.prescan_contract_out(item);
                        }
                    }
                    "contract/out" => {
                        self.prescan_contract_out(expr);
                    }
                    "define/contract" => {
                        self.prescan_define_contract(list);
                    }
                    "define-syntax" => {
                        if let Some(name) = list.args.get(1).and_then(ident_name) {
                            self.macros.insert(name.to_string());
                        }
                    }
                    "define-syntax-rule" => {
                        if let Some(target) = list.args.get(1) {
                            let name = match target {
                                ExprKind::List(header) => header.args.first().and_then(ident_name),
                                _ => ident_name(target),
                            };
                            if let Some(name) = name {
                                self.macros.insert(name.to_string());
                            }
                        }
                    }
                    "defmodule" => {
                        for sub in list.args.iter().skip(2) {
                            self.prescan_top_level(sub);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn prescan_contract_out(&mut self, expr: &ExprKind) {
        let ExprKind::List(list) = expr else {
            return;
        };
        if list.args.first().and_then(ident_name) != Some("contract/out") {
            return;
        }
        if list.args.len() < 3 {
            return;
        }
        if let Some(name) = ident_name(&list.args[1]) {
            let ty = TypeInfo::from_contract_expr(&list.args[2]);
            self.define_var(name.to_string(), ty);
        }
    }

    fn prescan_define_contract(&mut self, list: &List) {
        if list.args.len() < 4 {
            return;
        }
        let contract_ty = TypeInfo::from_contract_expr(&list.args[2]);
        match &list.args[1] {
            ExprKind::List(header) => {
                if let Some(name) = header.args.first().and_then(ident_name) {
                    let ty = match contract_ty {
                        TypeInfo::Function(c) => TypeInfo::Function(c),
                        other => {
                            let param_count = if header.improper {
                                header.args.len().saturating_sub(2)
                            } else {
                                header.args.len().saturating_sub(1)
                            };
                            let contract = if header.improper {
                                StaticContract::variadic(
                                    vec![TypeInfo::Unknown; param_count],
                                    TypeInfo::Unknown,
                                    other,
                                )
                            } else {
                                StaticContract::fixed(vec![TypeInfo::Unknown; param_count], other)
                            };
                            TypeInfo::Function(Box::new(contract))
                        }
                    };
                    self.define_var(name.to_string(), ty);
                }
            }
            ExprKind::Atom(_) => {
                if let Some(name) = ident_name(&list.args[1]) {
                    self.define_var(name.to_string(), contract_ty);
                }
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, expr: &ExprKind) -> TypeInfo {
        match expr {
            ExprKind::Atom(atom) => self.check_atom(atom),
            ExprKind::If(if_expr) => self.check_if(if_expr),
            ExprKind::Let(let_expr) => self.check_let(let_expr),
            ExprKind::Define(def) => self.check_define(def),
            ExprKind::LambdaFunction(lambda) => self.check_lambda(lambda, None),
            ExprKind::Begin(begin) => self.check_begin(begin),
            ExprKind::Return(ret) => self.check_expr(&ret.expr),
            ExprKind::Quote(quote) => self.check_quote(quote),
            ExprKind::Set(set) => self.check_set(set),
            ExprKind::Vector(vec_expr) => {
                for arg in &vec_expr.args {
                    self.check_expr(arg);
                }
                TypeInfo::Vector
            }
            ExprKind::List(list) => self.check_list(list),
            ExprKind::Macro(_) | ExprKind::SyntaxRules(_) | ExprKind::Require(_) => TypeInfo::Void,
        }
    }

    fn check_atom(&self, atom: &Atom) -> TypeInfo {
        match &atom.syn.ty {
            TokenType::Number(num) => match num.resolve() {
                NumberLiteral::Real(RealLiteral::Int(_)) => TypeInfo::Int,
                NumberLiteral::Real(RealLiteral::Float(_)) => TypeInfo::Float,
                _ => TypeInfo::Number,
            },
            TokenType::StringLiteral(_) => TypeInfo::String,
            TokenType::BooleanLiteral(_) => TypeInfo::Bool,
            TokenType::CharacterLiteral(_) => TypeInfo::Char,
            TokenType::Identifier(ident) => {
                let name = ident.resolve();
                if name == "void" {
                    return TypeInfo::Void;
                }
                self.lookup_var(name).unwrap_or(TypeInfo::Unknown)
            }
            TokenType::Keyword(_) => TypeInfo::Symbol,
            _ => TypeInfo::Unknown,
        }
    }

    fn check_quote(&self, quote: &Quote) -> TypeInfo {
        type_of_quoted_datum(&quote.expr)
    }

    fn check_begin(&mut self, begin: &Begin) -> TypeInfo {
        let mut last = TypeInfo::Void;
        for expr in &begin.exprs {
            last = self.check_expr(expr);
        }
        last
    }

    fn check_set(&mut self, set: &Set) -> TypeInfo {
        let val_ty = self.check_expr(&set.expr);
        if let Some(name) = ident_name(&set.variable) {
            if let Some(existing) = self.lookup_var(name) {
                let widened = TypeInfo::union(existing, val_ty);
                self.define_var(name.to_string(), widened);
            }
        }
        TypeInfo::Void
    }

    fn check_define(&mut self, def: &Define) -> TypeInfo {
        let name = ident_name(&def.name).map(ToString::to_string);
        let existing_contract = name
            .as_deref()
            .and_then(|n| self.lookup_current_scope(n))
            .and_then(|t| match t {
                TypeInfo::Function(c) => Some(*c),
                _ => None,
            });

        match &def.body {
            ExprKind::LambdaFunction(lambda) => {
                let fn_ty = self.check_lambda(lambda, existing_contract.as_ref());
                if let Some(n) = name {
                    // Preserve explicit `contract/out` signature if present.
                    if existing_contract.is_none() {
                        self.define_var(n, fn_ty);
                    }
                }
            }
            other => {
                let val_ty = self.check_expr(other);
                if let Some(n) = name {
                    if let Some(expected) = self.lookup_current_scope(&n) {
                        self.check_type_compatibility(&val_ty, &expected, other.span(), || {
                            format!(
                                "definition `{n}` has type {val_ty}, which does not satisfy contract {expected}"
                            )
                        });
                    } else {
                        let binding_ty = self.binding_type(&n, val_ty);
                        self.define_var(n, binding_ty);
                    }
                }
            }
        }
        TypeInfo::Void
    }

    fn check_lambda(
        &mut self,
        lambda: &LambdaFunction,
        contract: Option<&StaticContract>,
    ) -> TypeInfo {
        self.push_scope();
        let fixed_count = if lambda.rest {
            lambda.args.len().saturating_sub(1)
        } else {
            lambda.args.len()
        };

        for (i, arg) in lambda.args.iter().enumerate() {
            let param_name = match arg {
                ExprKind::List(opt) => {
                    if let Some(default_expr) = opt.args.get(1) {
                        self.check_expr(default_expr);
                    }
                    opt.args.first().and_then(ident_name)
                }
                _ => ident_name(arg),
            };
            if let Some(param_name) = param_name {
                let param_ty = if lambda.rest && i == fixed_count {
                    match contract.and_then(|c| c.rest.as_deref()) {
                        Some(elem) => TypeInfo::List(Box::new(elem.clone())),
                        None => TypeInfo::List(Box::new(TypeInfo::Any)),
                    }
                } else {
                    contract
                        .and_then(|c| c.param_type_at(i))
                        .cloned()
                        .unwrap_or(TypeInfo::Unknown)
                };
                self.define_var(param_name.to_string(), param_ty);
            }
        }

        let body_ty = self.check_expr(&lambda.body);
        self.pop_scope();

        if let Some(c) = contract {
            self.check_type_compatibility(&body_ty, &c.ret, lambda.body.span(), || {
                format!(
                    "function body returns {body_ty}, which does not satisfy contract return type {}",
                    c.ret
                )
            });
            TypeInfo::Function(Box::new(c.clone()))
        } else {
            let mut inferred = lambda_untyped_contract(lambda);
            inferred.ret = Box::new(body_ty);
            TypeInfo::Function(Box::new(inferred))
        }
    }

    fn check_let(&mut self, let_expr: &Let) -> TypeInfo {
        let mut evaluated = Vec::with_capacity(let_expr.bindings.len());
        for (lhs, rhs) in &let_expr.bindings {
            let rhs_ty = self.check_expr(rhs);
            evaluated.push((lhs, rhs_ty));
        }

        self.push_scope();
        for (lhs, rhs_ty) in evaluated {
            if let Some(name) = ident_name(lhs) {
                let binding_ty = self.binding_type(name, rhs_ty);
                self.define_var(name.to_string(), binding_ty);
            }
        }
        let body_ty = self.check_expr(&let_expr.body_expr);
        self.pop_scope();
        body_ty
    }

    fn check_if(&mut self, if_expr: &If) -> TypeInfo {
        self.check_expr(&if_expr.test_expr);
        let narrowing = Self::extract_narrowing(&if_expr.test_expr);

        self.push_scope();
        self.apply_narrowings(&narrowing.when_true);
        let then_ty = self.check_expr(&if_expr.then_expr);
        self.pop_scope();

        self.push_scope();
        self.apply_narrowings(&narrowing.when_false);
        let else_ty = self.check_expr(&if_expr.else_expr);
        self.pop_scope();

        TypeInfo::union(then_ty, else_ty)
    }

    fn check_list(&mut self, list: &List) -> TypeInfo {
        let Some(first) = list.args.first() else {
            return TypeInfo::Null;
        };

        if let Some(head) = ident_name(first) {
            match head {
                "define/contract" => return self.check_define_contract(list),
                "provide" | "contract/out" | "define-syntax" | "define-syntax-rule" => {
                    return TypeInfo::Void
                }
                "cond" => return self.check_cond(list),
                "and" => return self.check_and(list),
                "or" => return self.check_or(list),
                "when" => return self.check_when_unless(list, true),
                "unless" => return self.check_when_unless(list, false),
                "let" => return self.check_list_let(list),
                "let*" => return self.check_let_star(list),
                "letrec" | "letrec*" => return self.check_letrec(list),
                "quasiquote" => return TypeInfo::Unknown,
                _ => {
                    if self.macros.contains(head) {
                        return TypeInfo::Unknown;
                    }
                }
            }
        }

        self.check_call(list)
    }

    fn check_define_contract(&mut self, list: &List) -> TypeInfo {
        if list.args.len() < 4 {
            return TypeInfo::Void;
        }
        let contract_expr = &list.args[2];
        let contract_ty = TypeInfo::from_contract_expr(contract_expr);

        match &list.args[1] {
            ExprKind::List(header) => {
                let Some(fn_name) = header.args.first().and_then(ident_name) else {
                    return TypeInfo::Void;
                };
                let param_exprs = &header.args[1..];
                let fixed_count = if header.improper {
                    param_exprs.len().saturating_sub(1)
                } else {
                    param_exprs.len()
                };

                let fn_contract = match &contract_ty {
                    TypeInfo::Function(c) => Some(c.as_ref().clone()),
                    _ => None,
                };

                if let Some(ref c) = fn_contract {
                    if !header.improper && c.rest.is_none() && c.params.len() != fixed_count {
                        self.emit_arity_mismatch(
                            contract_expr.span(),
                            format!(
                                "contract for `{fn_name}` specifies {} parameter(s), but definition has {fixed_count}",
                                c.params.len()
                            ),
                        );
                    }
                }

                self.push_scope();
                for (i, param_expr) in param_exprs.iter().enumerate() {
                    if let Some(param_name) = ident_name(param_expr) {
                        let param_ty = if header.improper && i == fixed_count {
                            match fn_contract.as_ref().and_then(|c| c.rest.as_deref()) {
                                Some(elem) => TypeInfo::List(Box::new(elem.clone())),
                                None => TypeInfo::List(Box::new(TypeInfo::Any)),
                            }
                        } else {
                            fn_contract
                                .as_ref()
                                .and_then(|c| c.param_type_at(i))
                                .cloned()
                                .unwrap_or(TypeInfo::Unknown)
                        };
                        self.define_var(param_name.to_string(), param_ty);
                    }
                }

                let mut body_ty = TypeInfo::Void;
                let mut last_span = list.location;
                for body_expr in &list.args[3..] {
                    last_span = body_expr.span();
                    body_ty = self.check_expr(body_expr);
                }
                self.pop_scope();

                if let Some(ref c) = fn_contract {
                    self.check_type_compatibility(&body_ty, &c.ret, last_span, || {
                        format!(
                            "`{fn_name}` returns {body_ty}, which does not satisfy contract return type {}",
                            c.ret
                        )
                    });
                }
            }
            ExprKind::Atom(_) => {
                if let Some(name) = ident_name(&list.args[1]) {
                    let val_ty = self.check_expr(&list.args[3]);
                    self.check_type_compatibility(&val_ty, &contract_ty, list.args[3].span(), || {
                        format!(
                            "`{name}` has type {val_ty}, which does not satisfy contract {contract_ty}"
                        )
                    });
                    self.define_var(name.to_string(), contract_ty);
                }
            }
            _ => {}
        }

        TypeInfo::Void
    }

    fn check_cond(&mut self, list: &List) -> TypeInfo {
        let mut accumulated_else: Vec<(String, NarrowOp)> = Vec::new();
        let mut result_ty: Option<TypeInfo> = None;

        for clause_expr in &list.args[1..] {
            let ExprKind::List(clause) = clause_expr else {
                continue;
            };
            let Some(test_expr) = clause.args.first() else {
                continue;
            };

            let is_else = ident_name(test_expr) == Some("else");
            if is_else {
                self.push_scope();
                self.apply_narrowings(&accumulated_else);
                let mut branch_ty = TypeInfo::Void;
                for body_expr in &clause.args[1..] {
                    branch_ty = self.check_expr(body_expr);
                }
                self.pop_scope();
                result_ty = Some(match result_ty {
                    None => branch_ty,
                    Some(prev) => TypeInfo::union(prev, branch_ty),
                });
                break;
            }

            // Evaluate the test under accumulated negative narrowings from earlier clauses.
            self.push_scope();
            self.apply_narrowings(&accumulated_else);
            let test_ty = self.check_expr(test_expr);
            let narrowing = Self::extract_narrowing(test_expr);
            self.pop_scope();

            // Evaluate the clause body under accumulated_else + narrowing.when_true.
            self.push_scope();
            self.apply_narrowings(&accumulated_else);
            self.apply_narrowings(&narrowing.when_true);
            let branch_ty = if clause.args.len() == 1 {
                test_ty
            } else if clause.args.len() == 3 && ident_name(&clause.args[1]) == Some("=>") {
                let proc_ty = self.check_expr(&clause.args[2]);
                if let TypeInfo::Function(c) = proc_ty {
                    *c.ret
                } else {
                    TypeInfo::Unknown
                }
            } else {
                let mut ty = TypeInfo::Void;
                for body_expr in &clause.args[1..] {
                    ty = self.check_expr(body_expr);
                }
                ty
            };
            self.pop_scope();

            result_ty = Some(match result_ty {
                None => branch_ty,
                Some(prev) => TypeInfo::union(prev, branch_ty),
            });

            accumulated_else.extend(narrowing.when_false);
        }

        result_ty.unwrap_or(TypeInfo::Void)
    }

    fn check_and(&mut self, list: &List) -> TypeInfo {
        if list.args.len() <= 1 {
            return TypeInfo::Bool;
        }
        self.push_scope();
        let mut last_ty = TypeInfo::Bool;
        for sub in &list.args[1..] {
            last_ty = self.check_expr(sub);
            let narrowing = Self::extract_narrowing(sub);
            self.apply_narrowings(&narrowing.when_true);
        }
        self.pop_scope();
        if list.args.len() == 2 {
            last_ty
        } else {
            TypeInfo::union(TypeInfo::Bool, last_ty)
        }
    }

    fn check_or(&mut self, list: &List) -> TypeInfo {
        if list.args.len() <= 1 {
            return TypeInfo::Bool;
        }
        self.push_scope();
        let mut result_ty: Option<TypeInfo> = None;
        for sub in &list.args[1..] {
            let ty = self.check_expr(sub);
            result_ty = Some(match result_ty {
                None => ty,
                Some(prev) => TypeInfo::union(prev, ty),
            });
            let narrowing = Self::extract_narrowing(sub);
            self.apply_narrowings(&narrowing.when_false);
        }
        self.pop_scope();
        result_ty.unwrap_or(TypeInfo::Bool)
    }

    fn check_when_unless(&mut self, list: &List, is_when: bool) -> TypeInfo {
        if list.args.len() < 2 {
            return TypeInfo::Void;
        }
        self.check_expr(&list.args[1]);
        let narrowing = Self::extract_narrowing(&list.args[1]);

        self.push_scope();
        if is_when {
            self.apply_narrowings(&narrowing.when_true);
        } else {
            self.apply_narrowings(&narrowing.when_false);
        }
        for body in &list.args[2..] {
            self.check_expr(body);
        }
        self.pop_scope();
        TypeInfo::Void
    }

    fn check_list_let(&mut self, list: &List) -> TypeInfo {
        // Named let: (let loop ((x init) ...) body ...)
        if list.args.len() >= 4 {
            if let Some(loop_name) = ident_name(&list.args[1]) {
                if let ExprKind::List(bindings_list) = &list.args[2] {
                    let mut names = Vec::new();
                    for binding in &bindings_list.args {
                        if let ExprKind::List(pair) = binding {
                            if pair.args.len() >= 2 {
                                self.check_expr(&pair.args[1]);
                                if let Some(var_name) = ident_name(&pair.args[0]) {
                                    names.push(var_name.to_string());
                                }
                            }
                        }
                    }
                    self.push_scope();
                    self.define_var(
                        loop_name.to_string(),
                        TypeInfo::Function(Box::new(StaticContract::fixed(
                            vec![TypeInfo::Unknown; names.len()],
                            TypeInfo::Unknown,
                        ))),
                    );
                    for var_name in names {
                        self.define_var(var_name, TypeInfo::Unknown);
                    }
                    let mut body_ty = TypeInfo::Void;
                    for body in &list.args[3..] {
                        body_ty = self.check_expr(body);
                    }
                    self.pop_scope();
                    return body_ty;
                }
            }
        }

        // Standard list-form let: (let ((x init) ...) body ...)
        if list.args.len() >= 3 {
            if let ExprKind::List(bindings_list) = &list.args[1] {
                let mut evaluated = Vec::new();
                for binding in &bindings_list.args {
                    if let ExprKind::List(pair) = binding {
                        if pair.args.len() >= 2 {
                            let ty = self.check_expr(&pair.args[1]);
                            if let Some(var_name) = ident_name(&pair.args[0]) {
                                evaluated.push((var_name.to_string(), ty));
                            }
                        }
                    }
                }
                self.push_scope();
                for (name, ty) in evaluated {
                    let binding_ty = self.binding_type(&name, ty);
                    self.define_var(name, binding_ty);
                }
                let mut body_ty = TypeInfo::Void;
                for body in &list.args[2..] {
                    body_ty = self.check_expr(body);
                }
                self.pop_scope();
                return body_ty;
            }
        }

        TypeInfo::Unknown
    }

    fn check_let_star(&mut self, list: &List) -> TypeInfo {
        if list.args.len() < 3 {
            return TypeInfo::Unknown;
        }
        self.push_scope();
        if let ExprKind::List(bindings_list) = &list.args[1] {
            for binding in &bindings_list.args {
                if let ExprKind::List(pair) = binding {
                    if pair.args.len() >= 2 {
                        let ty = self.check_expr(&pair.args[1]);
                        if let Some(var_name) = ident_name(&pair.args[0]) {
                            let binding_ty = self.binding_type(var_name, ty);
                            self.define_var(var_name.to_string(), binding_ty);
                        }
                    }
                }
            }
        }
        let mut body_ty = TypeInfo::Void;
        for body in &list.args[2..] {
            body_ty = self.check_expr(body);
        }
        self.pop_scope();
        body_ty
    }

    fn check_letrec(&mut self, list: &List) -> TypeInfo {
        if list.args.len() < 3 {
            return TypeInfo::Unknown;
        }
        self.push_scope();
        if let ExprKind::List(bindings_list) = &list.args[1] {
            for binding in &bindings_list.args {
                if let ExprKind::List(pair) = binding {
                    if pair.args.len() >= 2 {
                        if let Some(var_name) = ident_name(&pair.args[0]) {
                            let pre_ty = match &pair.args[1] {
                                ExprKind::LambdaFunction(l) => {
                                    TypeInfo::Function(Box::new(lambda_untyped_contract(l)))
                                }
                                _ => TypeInfo::Unknown,
                            };
                            let binding_ty = self.binding_type(var_name, pre_ty);
                            self.define_var(var_name.to_string(), binding_ty);
                        }
                    }
                }
            }
            for binding in &bindings_list.args {
                if let ExprKind::List(pair) = binding {
                    if pair.args.len() >= 2 {
                        let ty = self.check_expr(&pair.args[1]);
                        if let Some(var_name) = ident_name(&pair.args[0]) {
                            let binding_ty = self.binding_type(var_name, ty);
                            self.define_var(var_name.to_string(), binding_ty);
                        }
                    }
                }
            }
        }
        let mut body_ty = TypeInfo::Void;
        for body in &list.args[2..] {
            body_ty = self.check_expr(body);
        }
        self.pop_scope();
        body_ty
    }

    fn check_call(&mut self, list: &List) -> TypeInfo {
        let callee_expr = &list.args[0];
        let arg_exprs = &list.args[1..];
        let callee_name = ident_name(callee_expr);
        let callee_ty = self.check_expr(callee_expr);

        let mut arg_types = Vec::with_capacity(arg_exprs.len());
        for arg in arg_exprs {
            arg_types.push(self.check_expr(arg));
        }

        let contract = match callee_ty {
            TypeInfo::Function(c) => Some(*c),
            _ => callee_name.and_then(|n| self.builtins.get(n).cloned()),
        };

        let Some(contract) = contract else {
            return TypeInfo::Unknown;
        };

        let display_name = callee_name.unwrap_or("<lambda>");

        if !contract.accepts_arity(arg_exprs.len()) {
            let expected_desc = match contract.max_arity() {
                Some(max) if max == contract.min_arity() => {
                    format!("{} argument(s)", contract.min_arity())
                }
                Some(max) => format!("{}..={} arguments", contract.min_arity(), max),
                None => format!("at least {} argument(s)", contract.min_arity()),
            };
            self.emit_arity_mismatch(
                list.location,
                format!(
                    "expected {expected_desc} for `{display_name}`, found {}",
                    arg_exprs.len()
                ),
            );
            return *contract.ret;
        }

        for (i, (arg_expr, arg_ty)) in arg_exprs.iter().zip(arg_types.iter()).enumerate() {
            if let Some(expected_ty) = contract.param_type_at(i) {
                self.check_type_compatibility(arg_ty, expected_ty, arg_expr.span(), || {
                    format!(
                        "argument {} of `{display_name}` expects {expected_ty}, found {arg_ty}",
                        i + 1
                    )
                });
            }
        }

        // Specialize return types for polymorphic core builtins when argument types are known.
        if let Some(name) = callee_name {
            if let Some(refined) = refine_builtin_return(name, &arg_types) {
                return refined;
            }
        }

        *contract.ret
    }

    fn extract_narrowing(expr: &ExprKind) -> BranchNarrowing {
        let ExprKind::List(list) = expr else {
            return BranchNarrowing::default();
        };
        let Some(head) = list.args.first().and_then(ident_name) else {
            return BranchNarrowing::default();
        };

        // Negation: `(not e)` swaps true and false narrowings.
        if head == "not" && list.args.len() == 2 {
            return Self::extract_narrowing(&list.args[1]).negated();
        }

        // Conjunction: `(and e1 e2 ...)` implies all `when_true` facts when truthy.
        if head == "and" {
            if list.args.len() == 2 {
                return Self::extract_narrowing(&list.args[1]);
            }
            let mut when_true = Vec::new();
            for sub in &list.args[1..] {
                when_true.extend(Self::extract_narrowing(sub).when_true);
            }
            return BranchNarrowing {
                when_true,
                when_false: Vec::new(),
            };
        }

        // Disjunction: `(or e1 e2 ...)` implies all `when_false` facts when falsy,
        // and if all branches positively narrow the same variable, narrows it to their union.
        if head == "or" {
            if list.args.len() == 2 {
                return Self::extract_narrowing(&list.args[1]);
            }
            let mut when_false = Vec::new();
            let mut shared_var: Option<String> = None;
            let mut union_ty: Option<TypeInfo> = None;
            let mut can_union = list.args.len() > 1;

            for sub in &list.args[1..] {
                let n = Self::extract_narrowing(sub);
                when_false.extend(n.when_false);

                if can_union {
                    if n.when_true.len() == 1 {
                        if let (var, NarrowOp::Is(ty)) = &n.when_true[0] {
                            match &shared_var {
                                None => {
                                    shared_var = Some(var.clone());
                                    union_ty = Some(ty.clone());
                                }
                                Some(prev_var) if prev_var == var => {
                                    union_ty =
                                        Some(TypeInfo::union(union_ty.take().unwrap(), ty.clone()));
                                }
                                _ => {
                                    can_union = false;
                                }
                            }
                        } else {
                            can_union = false;
                        }
                    } else {
                        can_union = false;
                    }
                }
            }

            let when_true = if can_union {
                match (shared_var, union_ty) {
                    (Some(var), Some(ty)) => vec![(var, NarrowOp::Is(ty))],
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };

            return BranchNarrowing {
                when_true,
                when_false,
            };
        }

        // Predicate call: `(string? x)`, `(int? x)`, `(pair? x)`, etc.
        if list.args.len() == 2 {
            if let Some(var_name) = ident_name(&list.args[1]) {
                let pred_ty = TypeInfo::from_predicate_name(head);
                if !matches!(pred_ty, TypeInfo::Unknown | TypeInfo::Any) {
                    return BranchNarrowing {
                        when_true: vec![(var_name.to_string(), NarrowOp::Is(pred_ty.clone()))],
                        when_false: vec![(var_name.to_string(), NarrowOp::IsNot(pred_ty))],
                    };
                }
            }
        }

        BranchNarrowing::default()
    }

    fn apply_narrowings(&mut self, narrowings: &[(String, NarrowOp)]) {
        for (var_name, op) in narrowings {
            let current = self.lookup_var(var_name).unwrap_or(TypeInfo::Unknown);
            let narrowed = match op {
                NarrowOp::Is(target) => current.narrow_to(target),
                NarrowOp::IsNot(excluded) => current.subtract(excluded),
            };
            self.define_var(var_name.clone(), narrowed);
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn binding_type(&self, name: &str, inferred: TypeInfo) -> TypeInfo {
        if self.mutated_vars.contains(name) {
            TypeInfo::Unknown
        } else {
            inferred
        }
    }

    fn define_var(&mut self, name: String, ty: TypeInfo) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    fn lookup_current_scope(&self, name: &str) -> Option<TypeInfo> {
        self.scopes.last().and_then(|s| s.get(name).cloned())
    }

    fn lookup_var(&self, name: &str) -> Option<TypeInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(name) {
                return Some(ty.clone());
            }
        }
        self.builtins
            .get(name)
            .cloned()
            .map(|c| TypeInfo::Function(Box::new(c)))
    }

    fn emit_arity_mismatch(&mut self, span: Span, message: String) {
        self.diagnostics.push(ScrutinyDiagnostic {
            severity: ScrutinySeverity::Error,
            code: "arity-mismatch",
            message,
            span,
        });
    }

    fn check_type_compatibility(
        &mut self,
        actual: &TypeInfo,
        expected: &TypeInfo,
        span: Span,
        message: impl FnOnce() -> String,
    ) {
        if actual.is_compatible_with(expected) {
            return;
        }
        if actual.is_partially_compatible_union(expected) {
            self.emit_type_warning(span, message());
        } else {
            self.emit_type_mismatch(span, message());
        }
    }

    fn emit_type_mismatch(&mut self, span: Span, message: String) {
        self.diagnostics.push(ScrutinyDiagnostic {
            severity: ScrutinySeverity::Error,
            code: "type-mismatch",
            message,
            span,
        });
    }

    fn emit_type_warning(&mut self, span: Span, message: String) {
        self.diagnostics.push(ScrutinyDiagnostic {
            severity: ScrutinySeverity::Warning,
            code: "type-mismatch",
            message,
            span,
        });
    }
}

/// Parses raw Steel Scheme source and runs static contract, arity, and occurrence-typing
/// scrutiny without invoking the VM.
pub fn scrutinize_source(source: &str) -> Vec<ScrutinyDiagnostic> {
    let mut scrutinizer = Scrutinizer::new();
    let parsed: Result<Vec<ExprKind>, _> = Parser::new(source, SourceId::none())
        .without_lowering()
        .map(|x| x.and_then(lower_macro_and_require_definitions))
        .map(|res| {
            res.and_then(|mut expr| {
                if !matches!(expr, ExprKind::Macro(_)) {
                    lower_entire_ast(&mut expr)?;
                }
                Ok(expr)
            })
        })
        .collect();
    match parsed {
        Ok(exprs) => {
            scrutinizer.scrutinize_exprs(&exprs);
            scrutinizer.into_diagnostics()
        }
        Err(err) => vec![ScrutinyDiagnostic {
            severity: ScrutinySeverity::Error,
            code: "parse-error",
            message: err.to_string(),
            span: err.span(),
        }],
    }
}

fn ident_name(expr: &ExprKind) -> Option<&str> {
    if let ExprKind::Atom(atom) = expr {
        if let TokenType::Identifier(ident) = &atom.syn.ty {
            return Some(ident.resolve());
        }
    }
    None
}

fn is_ellipses(expr: &ExprKind) -> bool {
    match expr {
        ExprKind::Atom(atom) => match &atom.syn.ty {
            TokenType::Ellipses => true,
            TokenType::Identifier(ident) => ident.resolve() == "...",
            _ => false,
        },
        _ => false,
    }
}

fn lambda_untyped_contract(lambda: &LambdaFunction) -> StaticContract {
    let fixed_slice = if lambda.rest {
        &lambda.args[..lambda.args.len().saturating_sub(1)]
    } else {
        &lambda.args[..]
    };
    let mut required_count = 0usize;
    let mut optional_count = 0usize;
    for arg in fixed_slice {
        if matches!(arg, ExprKind::List(_)) {
            optional_count += 1;
        } else {
            required_count += 1;
        }
    }
    if lambda.rest {
        StaticContract {
            params: vec![TypeInfo::Unknown; required_count],
            optional_params: vec![TypeInfo::Unknown; optional_count],
            rest: Some(Box::new(TypeInfo::Unknown)),
            ret: Box::new(TypeInfo::Unknown),
        }
    } else {
        StaticContract::with_optional(
            vec![TypeInfo::Unknown; required_count],
            vec![TypeInfo::Unknown; optional_count],
            TypeInfo::Unknown,
        )
    }
}

fn type_of_quoted_datum(expr: &ExprKind) -> TypeInfo {
    match expr {
        ExprKind::Atom(atom) => match &atom.syn.ty {
            TokenType::Identifier(_) | TokenType::Keyword(_) => TypeInfo::Symbol,
            TokenType::Number(num) => match num.resolve() {
                NumberLiteral::Real(RealLiteral::Int(_)) => TypeInfo::Int,
                NumberLiteral::Real(RealLiteral::Float(_)) => TypeInfo::Float,
                _ => TypeInfo::Number,
            },
            TokenType::StringLiteral(_) => TypeInfo::String,
            TokenType::BooleanLiteral(_) => TypeInfo::Bool,
            TokenType::CharacterLiteral(_) => TypeInfo::Char,
            _ => TypeInfo::Symbol,
        },
        ExprKind::List(list) => {
            if list.args.is_empty() {
                return TypeInfo::Null;
            }
            let mut elem_ty: Option<TypeInfo> = None;
            for item in &list.args {
                let item_ty = type_of_quoted_datum(item);
                elem_ty = Some(match elem_ty {
                    None => item_ty,
                    Some(prev) => TypeInfo::union(prev, item_ty),
                });
            }
            TypeInfo::List(Box::new(elem_ty.unwrap_or(TypeInfo::Any)))
        }
        ExprKind::Vector(_) => TypeInfo::Vector,
        _ => TypeInfo::Unknown,
    }
}

fn refine_builtin_return(name: &str, arg_types: &[TypeInfo]) -> Option<TypeInfo> {
    match name {
        "+" | "*" | "-" => {
            if arg_types.is_empty() {
                return Some(TypeInfo::Int);
            }
            if arg_types.iter().all(|t| matches!(t, TypeInfo::Int)) {
                return Some(TypeInfo::Int);
            }
            if arg_types.iter().any(|t| matches!(t, TypeInfo::Float)) {
                return Some(TypeInfo::Float);
            }
            Some(TypeInfo::Number)
        }
        "add1" | "sub1" | "abs" => match arg_types.first() {
            Some(TypeInfo::Int) => Some(TypeInfo::Int),
            Some(TypeInfo::Float) => Some(TypeInfo::Float),
            _ => Some(TypeInfo::Number),
        },
        "list" => {
            if arg_types.is_empty() {
                return Some(TypeInfo::Null);
            }
            let mut elem: Option<TypeInfo> = None;
            for ty in arg_types {
                elem = Some(match elem {
                    None => ty.clone(),
                    Some(prev) => TypeInfo::union(prev, ty.clone()),
                });
            }
            Some(TypeInfo::List(Box::new(elem.unwrap_or(TypeInfo::Any))))
        }
        "cons" => {
            if arg_types.len() == 2 {
                Some(TypeInfo::Pair(
                    Box::new(arg_types[0].clone()),
                    Box::new(arg_types[1].clone()),
                ))
            } else {
                None
            }
        }
        "car" | "first" => match arg_types.first() {
            Some(TypeInfo::Pair(a, _)) => Some(a.as_ref().clone()),
            Some(TypeInfo::List(elem)) => Some(elem.as_ref().clone()),
            _ => Some(TypeInfo::Unknown),
        },
        "cdr" | "rest" => match arg_types.first() {
            Some(TypeInfo::Pair(_, d)) => Some(d.as_ref().clone()),
            Some(TypeInfo::List(elem)) => Some(TypeInfo::List(elem.clone())),
            _ => Some(TypeInfo::Unknown),
        },
        "reverse" => match arg_types.first() {
            Some(TypeInfo::List(elem)) => Some(TypeInfo::List(elem.clone())),
            Some(TypeInfo::Null) => Some(TypeInfo::Null),
            _ => None,
        },
        "list-ref" => match arg_types.first() {
            Some(TypeInfo::List(elem)) => Some(elem.as_ref().clone()),
            _ => Some(TypeInfo::Unknown),
        },
        _ => None,
    }
}

fn default_builtins() -> FxHashMap<&'static str, StaticContract> {
    let mut map = FxHashMap::default();
    let any_list = TypeInfo::List(Box::new(TypeInfo::Any));
    let any_pair = TypeInfo::Pair(Box::new(TypeInfo::Any), Box::new(TypeInfo::Any));
    let any_proc = TypeInfo::Function(Box::new(StaticContract::variadic(
        Vec::new(),
        TypeInfo::Any,
        TypeInfo::Any,
    )));

    // String operations
    map.insert(
        "string-length",
        StaticContract::fixed(vec![TypeInfo::String], TypeInfo::Int),
    );
    map.insert(
        "string-append",
        StaticContract::variadic(Vec::new(), TypeInfo::String, TypeInfo::String),
    );
    map.insert(
        "substring",
        StaticContract::with_optional(
            vec![TypeInfo::String, TypeInfo::Int],
            vec![TypeInfo::Int],
            TypeInfo::String,
        ),
    );
    map.insert(
        "string-ref",
        StaticContract::fixed(vec![TypeInfo::String, TypeInfo::Int], TypeInfo::Char),
    );
    map.insert(
        "string->list",
        StaticContract::fixed(
            vec![TypeInfo::String],
            TypeInfo::List(Box::new(TypeInfo::Char)),
        ),
    );
    map.insert(
        "string->number",
        StaticContract::fixed(
            vec![TypeInfo::String],
            TypeInfo::Union(vec![TypeInfo::Number, TypeInfo::Bool]),
        ),
    );
    map.insert(
        "string->symbol",
        StaticContract::fixed(vec![TypeInfo::String], TypeInfo::Symbol),
    );
    for op in [
        "string-upcase",
        "string-downcase",
        "trim",
        "trim-start",
        "trim-end",
    ] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::String], TypeInfo::String),
        );
    }
    for op in [
        "string-contains?",
        "starts-with?",
        "ends-with?",
        "string=?",
        "string<?",
        "string>?",
        "string<=?",
        "string>=?",
    ] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::String, TypeInfo::String], TypeInfo::Bool),
        );
    }
    map.insert(
        "split-whitespace",
        StaticContract::fixed(
            vec![TypeInfo::String],
            TypeInfo::List(Box::new(TypeInfo::String)),
        ),
    );
    map.insert(
        "split-many",
        StaticContract::fixed(
            vec![TypeInfo::String, TypeInfo::String],
            TypeInfo::List(Box::new(TypeInfo::String)),
        ),
    );

    // Numeric & arithmetic operations
    map.insert(
        "+",
        StaticContract::variadic(Vec::new(), TypeInfo::Number, TypeInfo::Number),
    );
    map.insert(
        "*",
        StaticContract::variadic(Vec::new(), TypeInfo::Number, TypeInfo::Number),
    );
    map.insert(
        "-",
        StaticContract::variadic(vec![TypeInfo::Number], TypeInfo::Number, TypeInfo::Number),
    );
    map.insert(
        "/",
        StaticContract::variadic(vec![TypeInfo::Number], TypeInfo::Number, TypeInfo::Number),
    );
    for op in ["add1", "sub1", "abs"] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::Number], TypeInfo::Number),
        );
    }
    for op in ["zero?", "positive?", "negative?"] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::Number], TypeInfo::Bool),
        );
    }
    for op in ["even?", "odd?"] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::Int], TypeInfo::Bool),
        );
    }
    for op in ["modulo", "remainder", "quotient"] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::Int, TypeInfo::Int], TypeInfo::Int),
        );
    }
    for op in ["=", "<", ">", "<=", ">="] {
        map.insert(
            op,
            StaticContract::variadic(
                vec![TypeInfo::Number, TypeInfo::Number],
                TypeInfo::Number,
                TypeInfo::Bool,
            ),
        );
    }
    for op in ["min", "max"] {
        map.insert(
            op,
            StaticContract::variadic(vec![TypeInfo::Number], TypeInfo::Number, TypeInfo::Number),
        );
    }
    map.insert(
        "number->string",
        StaticContract::with_optional(
            vec![TypeInfo::Number],
            vec![TypeInfo::Int],
            TypeInfo::String,
        ),
    );

    // List & pair operations
    map.insert(
        "cons",
        StaticContract::fixed(vec![TypeInfo::Any, TypeInfo::Any], any_pair.clone()),
    );
    map.insert(
        "car",
        StaticContract::fixed(vec![any_pair.clone()], TypeInfo::Any),
    );
    map.insert(
        "first",
        StaticContract::fixed(vec![any_pair.clone()], TypeInfo::Any),
    );
    map.insert(
        "cdr",
        StaticContract::fixed(vec![any_pair.clone()], TypeInfo::Any),
    );
    map.insert("rest", StaticContract::fixed(vec![any_pair], TypeInfo::Any));
    map.insert(
        "list",
        StaticContract::variadic(Vec::new(), TypeInfo::Any, any_list.clone()),
    );
    map.insert(
        "length",
        StaticContract::fixed(vec![any_list.clone()], TypeInfo::Int),
    );
    map.insert(
        "reverse",
        StaticContract::fixed(vec![any_list.clone()], any_list.clone()),
    );
    map.insert(
        "append",
        StaticContract::variadic(Vec::new(), any_list.clone(), any_list.clone()),
    );
    map.insert(
        "list-ref",
        StaticContract::fixed(vec![any_list.clone(), TypeInfo::Int], TypeInfo::Any),
    );
    map.insert(
        "map",
        StaticContract::variadic(
            vec![any_proc.clone(), any_list.clone()],
            any_list.clone(),
            any_list.clone(),
        ),
    );
    map.insert(
        "filter",
        StaticContract::fixed(vec![any_proc, any_list.clone()], any_list.clone()),
    );

    // Hash operations
    map.insert(
        "hash",
        StaticContract::variadic(Vec::new(), TypeInfo::Any, TypeInfo::Hash),
    );
    map.insert(
        "hash-get",
        StaticContract::fixed(vec![TypeInfo::Hash, TypeInfo::Any], TypeInfo::Any),
    );
    map.insert(
        "hash-ref",
        StaticContract::with_optional(
            vec![TypeInfo::Hash, TypeInfo::Any],
            vec![TypeInfo::Any],
            TypeInfo::Any,
        ),
    );
    map.insert(
        "hash-try-get",
        StaticContract::fixed(vec![TypeInfo::Hash, TypeInfo::Any], TypeInfo::Any),
    );
    map.insert(
        "hash-insert",
        StaticContract::fixed(
            vec![TypeInfo::Hash, TypeInfo::Any, TypeInfo::Any],
            TypeInfo::Hash,
        ),
    );
    map.insert(
        "hash-remove",
        StaticContract::fixed(vec![TypeInfo::Hash, TypeInfo::Any], TypeInfo::Hash),
    );
    map.insert(
        "hash-contains?",
        StaticContract::fixed(vec![TypeInfo::Hash, TypeInfo::Any], TypeInfo::Bool),
    );
    map.insert(
        "hash-keys->list",
        StaticContract::fixed(vec![TypeInfo::Hash], any_list.clone()),
    );
    map.insert(
        "hash-values->list",
        StaticContract::fixed(vec![TypeInfo::Hash], any_list),
    );
    map.insert(
        "hash-length",
        StaticContract::fixed(vec![TypeInfo::Hash], TypeInfo::Int),
    );

    // Vector operations
    map.insert(
        "vector",
        StaticContract::variadic(Vec::new(), TypeInfo::Any, TypeInfo::Vector),
    );
    map.insert(
        "vector-ref",
        StaticContract::fixed(vec![TypeInfo::Vector, TypeInfo::Int], TypeInfo::Any),
    );
    map.insert(
        "vector-length",
        StaticContract::fixed(vec![TypeInfo::Vector], TypeInfo::Int),
    );

    // Boolean, equality, symbol & IO operations
    map.insert(
        "not",
        StaticContract::fixed(vec![TypeInfo::Any], TypeInfo::Bool),
    );
    for op in ["equal?", "eq?", "eqv?"] {
        map.insert(
            op,
            StaticContract::fixed(vec![TypeInfo::Any, TypeInfo::Any], TypeInfo::Bool),
        );
    }
    map.insert(
        "symbol->string",
        StaticContract::fixed(vec![TypeInfo::Symbol], TypeInfo::String),
    );
    for op in ["display", "displayln", "println"] {
        map.insert(
            op,
            StaticContract::variadic(vec![TypeInfo::Any], TypeInfo::Any, TypeInfo::Void),
        );
    }
    map.insert(
        "error",
        StaticContract::variadic(Vec::new(), TypeInfo::Any, TypeInfo::Any),
    );

    // Type predicates
    for pred in [
        "string?",
        "int?",
        "integer?",
        "exact-integer?",
        "float?",
        "inexact?",
        "number?",
        "real?",
        "bool?",
        "boolean?",
        "hash?",
        "hash-table?",
        "list?",
        "null?",
        "empty?",
        "pair?",
        "symbol?",
        "char?",
        "vector?",
        "void?",
        "procedure?",
        "function?",
    ] {
        map.insert(
            pred,
            StaticContract::fixed(vec![TypeInfo::Any], TypeInfo::Bool),
        );
    }

    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_define_syntax_macro_invocations_without_false_arity_errors() {
        let src = r#"
            (define (helper a b)
              (+ a b))

            (define-syntax with-custom-syntax
              (syntax-rules ()
                [(_ (x y) body ...)
                 (let ((x 1) (y 2)) body ...)]))

            (with-custom-syntax (a b)
              (helper 1))
        "#;
        let diags = scrutinize_source(src);
        assert!(
            diags.is_empty(),
            "expected zero diagnostics for macro invocation subforms, got: {diags:?}"
        );
    }

    #[test]
    fn skips_define_syntax_rule_macro_invocations() {
        let src = r#"
            (define (takes-two a b) (+ a b))

            (define-syntax-rule (my-wrapper form)
              (quote form))

            (my-wrapper (takes-two 1))
        "#;
        let diags = scrutinize_source(src);
        assert!(
            diags.is_empty(),
            "expected zero diagnostics for define-syntax-rule invocation, got: {diags:?}"
        );
    }

    #[test]
    fn overlapping_union_types_emit_warning_not_error() {
        let src = r#"
            (define/contract (maybe-str x)
              (->/c (or/c string? bool?) int?)
              (string-length x))

            (define/contract (maybe-list xs)
              (->/c (or/c list? null?) any/c)
              (car xs))
        "#;
        let diags = scrutinize_source(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error)
            .collect();
        let warnings: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Warning && d.code == "type-mismatch")
            .collect();
        assert!(
            errors.is_empty(),
            "expected zero Error diagnostics for overlapping unions, got: {errors:?}"
        );
        assert_eq!(
            warnings.len(),
            2,
            "expected 2 Warning type-mismatch diagnostics for overlapping unions, got: {diags:?}"
        );
    }

    #[test]
    fn disjoint_union_non_union_and_arity_mismatches_still_emit_error() {
        let src = r#"
            (define/contract (disjoint x)
              (->/c (or/c string? bool?) number?)
              (+ x 1))

            (define/contract (bad-non-union s)
              (->/c string? int?)
              (+ s 1))

            (define (pair-sum a b) (+ a b))
            (pair-sum 1)
        "#;
        let diags = scrutinize_source(src);
        let type_errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error && d.code == "type-mismatch")
            .collect();
        let arity_errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error && d.code == "arity-mismatch")
            .collect();
        assert_eq!(
            type_errors.len(),
            2,
            "expected 2 Error type-mismatch diagnostics (disjoint union + non-union), got: {diags:?}"
        );
        assert_eq!(
            arity_errors.len(),
            1,
            "expected 1 Error arity-mismatch diagnostic, got: {diags:?}"
        );
    }

    #[test]
    fn handles_optional_define_params_and_mutated_bindings() {
        let src = r#"
            (define (greet name (prefix "hi"))
              (string-append prefix " " name))
            (greet "world")
            (greet "world" "hello")
            (greet)

            (define cached #f)
            (define (read-cached)
              (and cached (car cached)))
            (define (write-cached pair)
              (set! cached pair))

            (define (let-star-mutated)
              (let* ((label #f)
                     (read-label (lambda () (and label (string-length label))))
                     (write-label (lambda (s) (set! label s))))
                (write-label "ok")
                (read-label)))
        "#;
        let diags = scrutinize_source(src);
        let arity_errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error && d.code == "arity-mismatch")
            .collect();
        let type_errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error && d.code == "type-mismatch")
            .collect();
        assert_eq!(
            arity_errors.len(),
            1,
            "expected 1 arity error for (greet) with 0 args, got: {diags:?}"
        );
        assert!(
            type_errors.is_empty(),
            "expected zero type errors on set!-mutated binding initialized to #f, got: {diags:?}"
        );
    }

    #[test]
    fn define_syntax_template_with_ellipsis_let_bindings_parses_cleanly() {
        let src = r#"
            (define (extract obj key default)
              (if (hash? obj) (hash-try-get obj key) default))

            (define-syntax with-extracted-fields
              (syntax-rules ()
                [(_ obj ((var . spec) ...) body ...)
                 (let ((__tmp obj))
                   (let ((var (extract __tmp . spec)) ...)
                     body ...))]))

            (define (use-it h)
              (with-extracted-fields h ((a 'a #f) (b 'b 0))
                (list a b)))
        "#;
        let diags = scrutinize_source(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error)
            .collect();
        assert!(
            errors.is_empty(),
            "expected zero errors for syntax-rules template with ellipsis let bindings, got: {diags:?}"
        );
    }

    #[test]
    fn malformed_let_outside_macro_still_reports_parse_error() {
        let src = r#"
            (define (bad x)
              (let ((var (f x . spec)) ...)
                var))
        "#;
        let diags = scrutinize_source(src);
        let parse_errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == ScrutinySeverity::Error && d.code == "parse-error")
            .collect();
        assert_eq!(
            parse_errors.len(),
            1,
            "expected 1 parse-error for malformed let outside macro, got: {diags:?}"
        );
    }
}
