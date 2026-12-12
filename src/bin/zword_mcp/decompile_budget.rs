use std::io::{self, Write};

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

const FOLLOW_NEXT: &str = "Follow next_call to read the remaining lines.";

#[derive(Default)]
struct ByteCount(usize);

impl Write for ByteCount {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_bytes(value: &(impl Serialize + ?Sized)) -> Result<usize> {
    let mut size = ByteCount::default();
    serde_json::to_writer(&mut size, value)?;
    Ok(size.0)
}

fn ordinal(value: &Value) -> Option<usize> {
    value
        .as_u64()
        .and_then(|offset| usize::try_from(offset).ok())
}

fn cursor(call: &mut Value, from: usize, to: usize, budget: usize) -> Result<()> {
    let arguments = call
        .get_mut("arguments")
        .and_then(Value::as_object_mut)
        .context("decompile continuation must have arguments")?;
    if to > from {
        for name in [
            "instruction_limit",
            "instruction_address",
            "instruction_before",
            "immediates",
        ] {
            arguments.remove(name);
        }
    }
    arguments.insert("offset".into(), json!(to));
    arguments.insert("max_reply_bytes".into(), json!(budget));
    Ok(())
}

fn set_clipped(value: &mut Value, offset: usize, kept: usize, budget: usize) -> Result<()> {
    let next = offset
        .checked_add(kept)
        .context("decompile offset overflow")?;
    value["next_offset"] = json!(next);
    cursor(&mut value["next_call"], offset, next, budget)?;
    value["complete_text"] = json!(false);
    if value.get("lines_returned").is_some() {
        value["lines_returned"] = json!(kept);
    }
    if value.get("next").is_some() {
        value["next"] = json!(FOLLOW_NEXT);
    }
    Ok(())
}

fn retry_reply(
    value: &Value,
    mut continuation: Value,
    offset: usize,
    budget: usize,
    bytes_needed: Option<usize>,
) -> Result<Value> {
    cursor(&mut continuation, offset, offset, budget)?;
    let mut retry = json!({
        "status": "partial",
        "error": "reply_budget_too_small",
        "offset": offset,
        "retry_offset": offset,
        "complete_text": false,
        "max_reply_bytes": budget,
        "retry": continuation,
    });
    for name in ["binary_id", "address"] {
        if let Some(field) = value
            .get(name)
            .or_else(|| retry["retry"]["arguments"].get(name))
        {
            retry[name] = field.clone();
        }
    }
    if let Some(pin) = value["decompilation"].get("artifact_id") {
        retry["decompilation"]["artifact_id"] = pin.clone();
    }
    if let Some(pin) = value["decompilation"].get("graph_artifact_id") {
        retry["decompilation"]["graph_artifact_id"] = pin.clone();
    }
    if let Some(pin) = value["graph"].get("artifact_id") {
        retry["graph"]["artifact_id"] = pin.clone();
    }
    if let Some(required) = bytes_needed {
        retry["required_bytes"] = json!(required);
        retry["message"] = json!(if required <= super::page_budget::MAX_REPLY_BYTES {
            "Raise max_reply_bytes to at least required_bytes and retry this offset."
        } else {
            "This record exceeds the MCP reply limit. Read the same pinned artifact and offset with the Zword CLI."
        });
    } else {
        retry["retry"]["arguments"]["compact_evidence"] = json!(true);
        retry["message"] =
            json!("Retry with compact_evidence true to preserve multiline record boundaries.");
    }
    if json_bytes(&retry)? > budget {
        retry
            .as_object_mut()
            .context("expected retry object")?
            .remove("retry");
    }
    Ok(retry)
}

fn digits(value: usize) -> usize {
    (1 + value.checked_ilog10().unwrap_or(0)) as usize
}

fn required_for_retry(bytes: usize, budget: usize, budget_in_reply: bool) -> usize {
    if !budget_in_reply {
        return bytes;
    }
    let fixed_bytes = bytes - digits(budget);
    let mut minimum = bytes;
    loop {
        let adjusted = fixed_bytes + digits(minimum);
        if adjusted == minimum {
            return minimum;
        }
        minimum = adjusted;
    }
}

struct Prefix {
    count: usize,
    text_end: usize,
    first_required: usize,
}

fn fitting_prefix(
    costs: impl Iterator<Item = Result<(usize, usize)>>,
    offset: usize,
    empty_size: usize,
    has_lines_returned: bool,
    budget: usize,
) -> Result<Prefix> {
    let first = offset.checked_add(1).context("decompile offset overflow")?;
    let mut prefix = Prefix {
        count: 0,
        text_end: 0,
        first_required: 0,
    };
    let mut cumulative = 0;
    for (index, cost) in costs.enumerate() {
        let (encoded, end) = cost?;
        cumulative += encoded;
        let count = index + 1;
        let next = offset
            .checked_add(count)
            .context("decompile offset overflow")?;
        let cursor_extra = 2 * (digits(next) - digits(first));
        let count_extra = usize::from(has_lines_returned) * (digits(count) - 1);
        let required = empty_size + cumulative + cursor_extra + count_extra;
        if count == 1 {
            prefix.first_required = required;
        }
        if required > budget {
            break;
        }
        prefix.count = count;
        prefix.text_end = end;
    }
    Ok(prefix)
}

#[cfg(test)]
pub(super) fn fit_decompile_reply(
    value: Value,
    offset: usize,
    budget: usize,
    continuation: Value,
) -> Result<Value> {
    fit_decompile_reply_with_overhead(value, offset, budget, 0, continuation)
}

pub(super) fn fit_decompile_reply_with_overhead(
    mut value: Value,
    offset: usize,
    budget: usize,
    extra_overhead: usize,
    continuation: Value,
) -> Result<Value> {
    let effective_budget = budget.saturating_sub(extra_overhead);
    let next_offset = ordinal(&value["next_offset"]);
    if let Some(next) = next_offset {
        ensure!(
            next > offset,
            "decompile continuation does not advance at offset {offset}"
        );
        value["next_call"] = continuation.clone();
        cursor(&mut value["next_call"], offset, next, budget)?;
    }

    let original_bytes = json_bytes(&value)?;
    if original_bytes <= effective_budget {
        return Ok(value);
    }

    let original_required = required_for_retry(original_bytes, budget, next_offset.is_some())
        .saturating_add(extra_overhead);
    let key = if value["lines"].is_array() {
        "lines"
    } else if value["pseudocode"].is_string() {
        "pseudocode"
    } else {
        return retry_reply(
            &value,
            continuation,
            offset,
            budget,
            Some(original_required),
        );
    };
    let body = value[key].take();
    let row_count = if let Some(rows) = body.as_array() {
        rows.len()
    } else {
        let text = body.as_str().context("decompile pseudocode must be text")?;
        let displayed = text.bytes().filter(|&byte| byte == b'\n').count();
        let expected = ordinal(&value["lines_returned"])
            .or_else(|| ordinal(&value["next_offset"]).and_then(|end| end.checked_sub(offset)))
            .or_else(|| {
                ordinal(&value["decompilation"]["line_count"])
                    .and_then(|end| end.checked_sub(offset))
            });
        if (!text.is_empty() && !text.ends_with('\n'))
            || expected.is_some_and(|count| count != displayed)
        {
            return retry_reply(&value, continuation, offset, budget, None);
        }
        displayed
    };
    if row_count <= 1 {
        return retry_reply(
            &value,
            continuation,
            offset,
            budget,
            Some(original_required),
        );
    }

    value[key] = if key == "lines" { json!([]) } else { json!("") };
    value["next_call"] = continuation.clone();
    set_clipped(&mut value, offset, 1, budget)?;
    let empty_size = json_bytes(&value)?;
    let has_lines_returned = value.get("lines_returned").is_some();

    let (prefix, body) = match body {
        Value::Array(mut rows) => {
            let costs = rows
                .iter()
                .take(row_count - 1)
                .enumerate()
                .map(|(index, row)| Ok((json_bytes(row)? + usize::from(index != 0), 0)));
            let prefix = fitting_prefix(
                costs,
                offset,
                empty_size,
                has_lines_returned,
                effective_budget,
            )?;
            rows.truncate(prefix.count);
            (prefix, Value::Array(rows))
        }
        Value::String(mut text) => {
            let costs = text
                .split_inclusive('\n')
                .take(row_count - 1)
                .scan(0, |end, line| {
                    *end += line.len();
                    Some(json_bytes(line).map(|size| (size - 2, *end)))
                });
            let prefix = fitting_prefix(
                costs,
                offset,
                empty_size,
                has_lines_returned,
                effective_budget,
            )?;
            text.truncate(prefix.text_end);
            (prefix, Value::String(text))
        }
        _ => unreachable!("decompile page must have evidence lines or text"),
    };
    if prefix.count == 0 {
        let required = original_required.min(
            required_for_retry(prefix.first_required, budget, true).saturating_add(extra_overhead),
        );
        return retry_reply(&value, continuation, offset, budget, Some(required));
    }

    value[key] = body;
    set_clipped(&mut value, offset, prefix.count, budget)?;
    debug_assert!(json_bytes(&value).is_ok_and(|bytes| bytes <= effective_budget));
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn continuation() -> Value {
        json!({
            "tool": "decompile",
            "arguments": {
                "binary_id": "d".repeat(64),
                "address": "0x1000",
                "detail": "full",
                "types": false,
                "annotations": false,
                "classes": false,
                "with_evidence": true,
                "max_bytes": 32768,
                "instruction_limit": 32,
                "instruction_address": "0x1010",
                "instruction_before": 8,
                "immediates": true,
            },
        })
    }

    #[test]
    fn fits_exact_json_text_and_advances_over_whole_lines() -> Result<()> {
        let first = format!("{}\n", "α \\\"\t".repeat(120));
        let text = format!("{first}{}\n{}\n", "b".repeat(1300), "c".repeat(1200));
        let value = json!({
            "status": "complete",
            "offset": 9,
            "complete_text": true,
            "lines_returned": 3,
            "next_offset": null,
            "next": "This is the whole function.",
            "pseudocode": text,
            "decompilation": {"line_count": 12, "artifact_id": "f".repeat(64)},
        });
        let mut expected = value.clone();
        expected["pseudocode"] = json!(first);
        expected["next_call"] = continuation();
        set_clipped(&mut expected, 9, 1, 2000)?;
        let first_budget = json_bytes(&expected)?;
        let mut exact_budget = first_budget;
        set_clipped(&mut expected, 9, 1, exact_budget)?;
        exact_budget = json_bytes(&expected)?;
        set_clipped(&mut expected, 9, 1, exact_budget)?;
        let fitted = fit_decompile_reply(value.clone(), 9, exact_budget, continuation())?;
        assert_eq!(fitted, expected);
        assert_eq!(json_bytes(&fitted)?, exact_budget);
        assert_eq!(fitted["next_offset"], 10);
        assert_eq!(
            fitted["next_call"]["arguments"]["max_reply_bytes"],
            exact_budget
        );
        assert_eq!(fitted["decompilation"]["artifact_id"], "f".repeat(64));
        let retry = fit_decompile_reply(value, 9, exact_budget - 1, continuation())?;
        assert_eq!(retry["retry"]["arguments"]["offset"], 9);
        assert_eq!(retry["required_bytes"], exact_budget);
        assert!(retry.get("next_offset").is_none());
        Ok(())
    }

    #[test]
    fn evidence_keeps_whole_rows_and_uncut_cursor_gains_request_options() -> Result<()> {
        let rows = vec![
            json!({"text": "head", "source": {"address": "0x1000", "bytes": "c3"}}),
            json!({"text": "α\t".repeat(1000), "annotated_text": "\\\"".repeat(200)}),
        ];
        let value = json!({
            "status": "partial",
            "offset": 99,
            "lines": rows,
            "next_offset": 101,
            "next_call": {"tool": "decompile", "arguments": {"offset": 100}},
            "decompilation": {"line_count": 400, "artifact_id": "a".repeat(64)},
        });
        let small = fit_decompile_reply(value.clone(), 99, 1024, continuation())?;
        assert_eq!(small["lines"], json!([value["lines"][0]]));
        assert!(small.get("lines_returned").is_none());
        assert_eq!(small["next_offset"], 100);
        assert_eq!(small["next_call"]["arguments"]["offset"], 100);
        assert_eq!(small["next_call"]["arguments"]["annotations"], false);
        assert_eq!(small["next_call"]["arguments"]["detail"], "full");
        let full = fit_decompile_reply(value.clone(), 99, 16384, continuation())?;
        assert_eq!(full["lines"], value["lines"]);
        assert_eq!(full["next_offset"], 101);
        assert_eq!(full["next_call"]["arguments"]["offset"], 101);
        assert_eq!(full["next_call"]["arguments"]["max_reply_bytes"], 16384);
        for page in [&small, &full] {
            let arguments = &page["next_call"]["arguments"];
            for name in [
                "instruction_limit",
                "instruction_address",
                "instruction_before",
                "immediates",
            ] {
                assert!(arguments.get(name).is_none(), "unneeded {name}");
            }
            assert_eq!(arguments["with_evidence"], true);
        }
        Ok(())
    }

    #[test]
    fn oversized_single_line_and_multiline_mismatch_retry_same_offset() -> Result<()> {
        let one = json!({"lines": [{"text": "b".repeat(3000)}], "next_offset": null});
        let original_size = json_bytes(&one)?;
        let retry = fit_decompile_reply(one, 12, 1024, continuation())?;
        assert_eq!(retry["offset"], 12);
        assert_eq!(retry["required_bytes"], original_size);
        assert_eq!(retry["retry"]["arguments"]["offset"], 12);
        assert!(retry.get("next_offset").is_none());

        let mismatch = json!({
            "pseudocode": format!("{}\nextra\n", "a".repeat(2000)),
            "next_offset": 13,
            "decompilation": {"line_count": 14},
        });
        let mut expected_retry = continuation();
        expected_retry["arguments"]["with_evidence"] = json!(false);
        let retry = fit_decompile_reply(mismatch, 12, 1024, expected_retry.clone())?;
        expected_retry["arguments"]["compact_evidence"] = json!(true);
        expected_retry["arguments"]["offset"] = json!(12);
        expected_retry["arguments"]["max_reply_bytes"] = json!(1024);
        assert_eq!(retry["error"], "reply_budget_too_small");
        assert_eq!(retry["retry_offset"], 12);
        assert_eq!(retry["retry"], expected_retry);
        assert!(retry.get("required_bytes").is_none());
        assert!(retry.get("next_offset").is_none());
        Ok(())
    }

    #[test]
    fn prepares_and_small_terminal_replies_keep_the_original_shape() -> Result<()> {
        for value in [
            json!({"status": "preparing", "retry": continuation()}),
            json!({"status": "complete", "pseudocode": "ret;\n", "next_offset": null}),
            json!({"status": "not_found", "targets": []}),
        ] {
            assert_eq!(
                fit_decompile_reply(value.clone(), 0, 1024, continuation())?,
                value
            );
        }
        Ok(())
    }

    #[test]
    fn retry_minimum_counts_the_digits_of_the_larger_budget() -> Result<()> {
        let value = json!({
            "lines": [{"text": "a".repeat(12000)}, {"text": "b".repeat(12000)}],
            "next_offset": null,
        });
        let retry = fit_decompile_reply(value.clone(), 0, 1024, continuation())?;
        let minimum = ordinal(&retry["required_bytes"]).context("required retry bytes")?;
        let page = fit_decompile_reply(value, 0, minimum, continuation())?;
        assert_eq!(json_bytes(&page)?, minimum);
        assert_eq!(page["next_offset"], 1);
        assert_eq!(page["next_call"]["arguments"]["max_reply_bytes"], minimum);
        Ok(())
    }

    #[test]
    fn exact_prefix_counts_cursor_and_line_count_width_changes() -> Result<()> {
        let rows: Vec<_> = (0..10)
            .map(|index| json!({"text": format!("{index}{}", "é".repeat(75))}))
            .collect();
        let mut value =
            json!({"lines": rows, "lines_returned": 11, "offset": 90, "next_offset": null});
        let mut expected = value.clone();
        expected["next_call"] = continuation();
        set_clipped(&mut expected, 90, 10, 2000)?;
        let budget = json_bytes(&expected)?;
        set_clipped(&mut expected, 90, 10, budget)?;
        assert_eq!(json_bytes(&expected)?, budget);
        value["lines"]
            .as_array_mut()
            .unwrap()
            .push(json!({"text": "tail".repeat(2000)}));
        let reply = fit_decompile_reply(value.clone(), 90, budget, continuation())?;
        assert_eq!(reply, expected);
        assert_eq!(reply["next_offset"], 100);
        let tighter = fit_decompile_reply(value, 90, budget - 1, continuation())?;
        assert_eq!(tighter["lines_returned"], 9);
        assert_eq!(tighter["next_offset"], 99);
        Ok(())
    }
}
