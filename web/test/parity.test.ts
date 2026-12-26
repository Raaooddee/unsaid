import { expect, test } from "vitest";
import cases from "./parity.json";
import { context, informative, units } from "../src/text";

test.each(cases.map((c, i) => [i, c] as const))("case %i matches the Python pipeline", (_, c) => {
  const us = units(c.transcript);
  expect(us).toEqual(c.units);
  const keep = informative(us);
  expect(keep).toEqual(c.informative);
  expect(keep.map((i) => context(us, i))).toEqual(c.contexts);
});
