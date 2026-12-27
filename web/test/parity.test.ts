import { expect, test } from "vitest";
import cases from "./parity.json";
import picks from "./evidence.json";
import { evidence } from "../src/evidence";
import { context, informative, inputProblem, units } from "../src/text";

test.each(cases.map((c, i) => [i, c] as const))("case %i matches the Python pipeline", (_, c) => {
  const us = units(c.transcript);
  expect(us).toEqual(c.units);
  const keep = informative(us);
  expect(keep).toEqual(c.informative);
  expect(keep.map((i) => context(us, i))).toEqual(c.contexts);
});

test("empty input is refused with a reason before anything is downloaded", () => {
  expect(inputProblem("", "A note.")).toMatch(/nothing to check/);
  expect(inputProblem("Doctor: Okay. Thanks.", "A note.")).toMatch(/nothing to check/);
  expect(inputProblem("Doctor: Any allergies?\nPatient: Penicillin.", " \n")).toMatch(/Add the note/);
  expect(inputProblem("Doctor: Any allergies?\nPatient: Penicillin.", "No allergies.")).toBe("");
});

test("the same note sentences are picked as in Python", () => {
  for (const p of picks) expect(evidence(p.note, p.line, p.keep)).toBe(p.text);
});
