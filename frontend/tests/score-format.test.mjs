import assert from "node:assert/strict";
import test from "node:test";
import { formatScorePercent } from "../src/app/score-format.mjs";

test("formats ordinary API score fractions as percentages once", () => {
  assert.equal(formatScorePercent(0.145), "14.5");
  assert.equal(formatScorePercent(0.09657064265880007), "9.66");
});

test("preserves nonzero scores that one-decimal formatting rounded to 0.0%", () => {
  assert.equal(formatScorePercent(0.0000004), "0.00004");
});

test("represents an exact zero score as zero", () => {
  assert.equal(formatScorePercent(0), "0");
});
