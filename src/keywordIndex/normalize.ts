import { stemTurkish } from "./stemming.js";

const MAX_QUERY_TOKENS = 32;
const MIN_TOKEN_LENGTH = 2;
const PREFIX_MIN_LENGTH = 3;

/** Lower case with Turkish dotted and dotless i both as plain i first, so the Unicode default mapping is safe. */
function foldCase(text: string): string {
  return text.replace(/[İI]/g, "i").toLowerCase();
}

/** No diacritics and the dotless ı as plain i. This erases the vowel distinctions Turkish suffix harmony is read from. */
function foldDiacritics(text: string): string {
  return text.normalize("NFD").replace(/\p{M}/gu, "").replace(/ı/g, "i");
}

/**
 * Folds text to the form the keyword index stores and searches: lower case, no diacritics, Turkish dotted and
 * dotless i as plain i (İSTANBUL -> istanbul, çalışanları -> calisanlari).
 */
export function normalizeForKeywords(text: string): string {
  return foldDiacritics(foldCase(text));
}

/**
 * The form the keyword index stores and searches since Turkish stemming shipped: every word reduced to its stem
 * first ("sözleşmesinde" -> "sözleşme", "kitabı" -> "kitap"), then folded as above ("sozlesme", "kitap"). Stemming
 * must run before foldDiacritics, because its vowel-harmony checks read exactly the letters folding erases
 * (ç ğ ı ö ş ü), and after foldCase, because it expects lowercase. Both sides of the search go through this —
 * the index write and the question — so the stem and the inflected word meet on one token. Non-Turkish text
 * passes through unchanged: a word whose vowels fit no Turkish harmony keeps its ending.
 *
 * File names are folded with normalizeForKeywords instead: matching a name is a lookup, not a search — "politika"
 * and "politikalar" are two different files and must not fold into one.
 */
export function normalizeAndStemForKeywords(text: string): string {
  const stemmed = foldCase(text).replace(/[\p{L}]+/gu, (token) => {
    const stem = stemTurkish(token);
    // A stem shorter than the question tokenizer's minimum is one the question side is forbidden to ask for, so
    // storing it is dead weight — the word becomes invisible to keyword search in both directions ("line" stems
    // to "l" through a chance harmony fit). The word as written is stored instead: it matches itself, and its
    // family loses nothing it ever had.
    return stem.length < MIN_TOKEN_LENGTH && token.length >= MIN_TOKEN_LENGTH ? token : stem;
  });
  return foldDiacritics(stemmed);
}

/**
 * Turns a question into an FTS5 MATCH expression: any of its words (OR), each word carried in two forms when
 * they differ — its stem and the word as typed, both folded, words of 3+ characters as prefixes. The stem is
 * what the index stores, so it is the primary signal; the word as typed is the bridge that keeps three things
 * from costing recall:
 *   - indexes built before stemming shipped, whose terms are inflected forms — a hardened stem ("kitap") is not
 *     a prefix of the soft form stored there ("kitabi"), so the stem alone would miss what used to match;
 *   - words whose stem is too short to use ("günü" stems to "g", under the minimum length) — the word as typed
 *     still matches itself;
 *   - over-stemmed pairs the reference stemmer does not actually join.
 * The extra terms cost little: an OR term that matches nothing changes nothing, and the word as typed is longer
 * and more specific than its stem, so it matches less, not more. Returns null when no usable word is left.
 * Tokens hold only letters and digits, so quoting them is safe.
 */
export function buildKeywordQuery(question: string): string | null {
  const tokens = foldCase(question).match(/[\p{L}\p{N}]+/gu) ?? [];
  const seen = new Set<string>();
  const parts: string[] = [];
  const push = (form: string): void => {
    if (form.length < MIN_TOKEN_LENGTH || seen.has(form)) return;
    seen.add(form);
    parts.push(form.length >= PREFIX_MIN_LENGTH ? `"${form}"*` : `"${form}"`);
  };
  for (const token of tokens) {
    push(foldDiacritics(token.replace(/[\p{L}]+/gu, (letters) => stemTurkish(letters))));
    push(foldDiacritics(token));
    if (parts.length >= MAX_QUERY_TOKENS) break;
  }
  return parts.length > 0 ? parts.slice(0, MAX_QUERY_TOKENS).join(" OR ") : null;
}
