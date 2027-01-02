use steel::compiler::scrutinizer::{
    scrutinize_source, Scrutinizer, ScrutinyDiagnostic, ScrutinySeverity, StaticContract, TypeInfo,
};

fn has_code(diags: &[ScrutinyDiagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

#[test]
fn reports_arity_mismatch_on_user_defined_function() {
    let src = r#"
        (define (add a b) (+ a b))
        (add 1)
        (add 1 2 3)
    "#;
    let diags = scrutinize_source(src);
    let arity_diags: Vec<_> = diags
        .iter()
        .filter(|d| d.code == "arity-mismatch")
        .collect();
    assert_eq!(
        arity_diags.len(),
        2,
        "expected 2 arity errors, got: {diags:?}"
    );
    assert!(arity_diags
        .iter()
        .all(|d| d.severity == ScrutinySeverity::Error));
}

#[test]
fn respects_variadic_user_defined_functions() {
    let src = r#"
        (define (log-all prefix . items)
          (list prefix items))
        (log-all "info")
        (log-all "info" 1 2 3)
        (log-all)
    "#;
    let diags = scrutinize_source(src);
    assert_eq!(
        diags.len(),
        1,
        "expected 1 arity error for (log-all), got: {diags:?}"
    );
    assert_eq!(diags[0].code, "arity-mismatch");
}

#[test]
fn reports_arity_and_type_mismatch_on_core_builtins() {
    let src = r#"
        (string-length 42)
        (string-length "a" "b")
        (+ "nope" 1)
        (hash-get "not-a-hash" 'key)
    "#;
    let diags = scrutinize_source(src);
    assert!(
        has_code(&diags, "arity-mismatch"),
        "expected arity-mismatch: {diags:?}"
    );
    let type_diags: Vec<_> = diags.iter().filter(|d| d.code == "type-mismatch").collect();
    assert_eq!(
        type_diags.len(),
        3,
        "expected 3 type mismatches, got: {diags:?}"
    );
}

#[test]
fn checks_define_contract_call_sites_and_return_type_propagation() {
    let src = r#"
        (define/contract (greet name)
          (->/c string? string?)
          (string-append "hello " name))

        (define/contract (double n)
          (->/c int? int?)
          (+ n n))

        (greet "world")
        (double 21)
        (greet 123)
        (double (greet "world"))
    "#;
    let diags = scrutinize_source(src);
    let type_diags: Vec<_> = diags.iter().filter(|d| d.code == "type-mismatch").collect();
    assert_eq!(
        type_diags.len(),
        2,
        "expected 2 type mismatches (123 -> string?, greet result -> int?), got: {diags:?}"
    );
}

#[test]
fn checks_define_contract_body_return_type() {
    let src = r#"
        (define/contract (bad-return x)
          (->/c int? string?)
          (+ x 1))
    "#;
    let diags = scrutinize_source(src);
    assert!(
        has_code(&diags, "type-mismatch"),
        "expected return type mismatch diagnostic, got: {diags:?}"
    );
}

#[test]
fn checks_contract_out_in_provide_before_definition() {
    let src = r#"
        (provide
          (contract/out parse-count (->/c string? int?))
          (contract/out tag-list (->/c (listof string?) (listof string?))))

        (define (parse-count s)
          (string-length s))

        (define (tag-list xs)
          xs)

        (parse-count "ok")
        (parse-count #t)
        (tag-list (list "a" "b"))
        (tag-list (list 1 2))
    "#;
    let diags = scrutinize_source(src);
    let type_diags: Vec<_> = diags.iter().filter(|d| d.code == "type-mismatch").collect();
    assert_eq!(
        type_diags.len(),
        2,
        "expected 2 type mismatches (#t -> string?, (list 1 2) -> (listof string?)), got: {diags:?}"
    );
}

#[test]
fn supports_or_c_union_contracts_and_occurrence_narrowing_in_if() {
    let src = r#"
        (define/contract (describe x)
          (->/c (or/c string? int?) int?)
          (if (string? x)
              (string-length x)
              (+ x 1)))
    "#;
    let diags = scrutinize_source(src);
    assert!(
        diags.is_empty(),
        "expected zero diagnostics after occurrence narrowing, got: {diags:?}"
    );
}

#[test]
fn reports_un_narrowed_union_usage() {
    let src = r#"
        (define/contract (broken x)
          (->/c (or/c string? int?) int?)
          (string-length x))
    "#;
    let diags = scrutinize_source(src);
    assert!(
        has_code(&diags, "type-mismatch"),
        "expected type-mismatch for un-narrowed (or/c string? int?) passed to string-length, got: {diags:?}"
    );
}

#[test]
fn narrows_through_not_and_or_and_cond() {
    let src = r#"
        (define/contract (check-not x)
          (->/c (or/c string? int?) int?)
          (if (not (string? x))
              (+ x 1)
              (string-length x)))

        (define/contract (check-and x)
          (->/c (or/c string? bool?) any/c)
          (and (string? x) (string-length x)))

        (define/contract (check-or x)
          (->/c (or/c string? int?) any/c)
          (or (string? x) (+ x 1)))

        (define/contract (check-cond x)
          (->/c (or/c string? int? hash? list?) int?)
          (cond
            [(string? x) (string-length x)]
            [(int? x) (+ x 1)]
            [(hash? x) (hash-length x)]
            [else (length x)]))
    "#;
    let diags = scrutinize_source(src);
    assert!(
        diags.is_empty(),
        "expected zero diagnostics for not/and/or/cond narrowing, got: {diags:?}"
    );
}

#[test]
fn narrows_null_and_pair_predicates() {
    let src = r#"
        (define/contract (safe-head xs)
          (->/c (or/c null? pair?) any/c)
          (if (null? xs)
              0
              (car xs)))

        (define/contract (safe-head-2 xs)
          (->/c (or/c null? pair?) any/c)
          (if (pair? xs)
              (cdr xs)
              0))
    "#;
    let diags = scrutinize_source(src);
    assert!(
        diags.is_empty(),
        "expected zero diagnostics for null?/pair? narrowing, got: {diags:?}"
    );
}

#[test]
fn gradual_unknown_and_any_avoid_false_positives_on_untyped_code() {
    let src = r#"
        (define (dynamic-fn x y)
          (let ((z (unknown-external-fn x)))
            (if (some-custom-pred? z)
                (string-append z (number->string y))
                (hash-get z 'k))))

        (define/contract (takes-any x)
          (->/c any/c any/c)
          (string-length x))

        (dynamic-fn 1 "two")
        (takes-any 42)
        (takes-any "ok")
    "#;
    let diags = scrutinize_source(src);
    assert!(
        diags.is_empty(),
        "expected zero false positives on untyped/any/c code, got: {diags:?}"
    );
}

#[test]
fn exposes_public_types_and_scrutinizer_api() {
    let contract = StaticContract {
        params: vec![TypeInfo::String],
        optional_params: vec![],
        rest: None,
        ret: Box::new(TypeInfo::Int),
    };
    assert_eq!(contract.params.len(), 1);
    let scrutinizer = Scrutinizer::new();
    assert!(scrutinizer.diagnostics().is_empty());
}
