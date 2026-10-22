/** Format the API's 0..1 score fraction as a percentage without hiding small values. */
export function formatScorePercent(value) {
  return new Intl.NumberFormat("en-US", {
    maximumSignificantDigits: 3,
  }).format(value * 100);
}
