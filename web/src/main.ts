import "@fontsource-variable/newsreader";
import "@fontsource/atkinson-hyperlegible/400.css";
import "@fontsource/atkinson-hyperlegible/700.css";
import "./style.css";
import samples from "../../data/samples.json";
import saved from "./sample-results.json";
import comparison from "./comparison.json";
import report from "./report.json";
import type { Result } from "./pipeline";
import { renderReport } from "./report";
import { inputProblem, units } from "./text";

const $ = <T extends HTMLElement>(s: string) => document.querySelector<T>(s)!;
/** Everything on the page is built from text nodes, so pasted notes can never inject markup. */
function el(tag: string, props: Record<string, unknown> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

const OWN = "own";
let current = samples[0].id;
let job = 0;
let worker: Worker | null = null;
const status = (t: string) => ($("#status").textContent = t);
const check = $<HTMLButtonElement>("#check");
const sheets = $(".sheets");

function showNote(note: string) {
  $("#note").replaceChildren(
    ...note.split(/\n+/).filter((l) => l.trim()).map((l) => el(l === l.toUpperCase() && /[A-Z]/.test(l) ? "h3" : "p", { textContent: l })),
  );
}

function showVisit(transcript: string) {
  $("#lines").replaceChildren(
    ...units(transcript).map((u) => el("li", { className: u.speaker === "doctor" ? "doctor" : "patient", tabIndex: -1 }, el("b", { textContent: `${u.speaker[0].toUpperCase()}${u.speaker.slice(1)}` }), u.text)),
  );
}

function choose(id: string) {
  current = id;
  job++; // a check still running for another visit must not overwrite this one
  check.disabled = false;
  for (const b of document.querySelectorAll<HTMLButtonElement>(".visits button")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
  $(".own").hidden = id !== OWN;
  sheets.hidden = id === OWN;
  $("#findings").replaceChildren();
  const s = samples.find((x) => x.id === id);
  if (s) {
    showVisit(s.transcript);
    showNote(s.note);
  }
  status(s ? "" : `The first check downloads the two models (about ${report.download_mb} MB). A computer on Wi-Fi works best.`);
}

function show(r: Result) {
  const rows = [...document.querySelectorAll<HTMLLIElement>("#lines li")];
  rows.forEach((x) => x.classList.remove("gap", "now"));
  const list = (tier: "alert" | "minor") =>
    r.omissions.filter((o) => o.tier === tier).map((o, i) => {
      const li = rows[o.line];
      if (tier === "alert") li.classList.add("gap");
      const text = li.lastChild!.textContent!;
      const b = el("button", { type: "button" },
        el("span", { className: "caret", ariaHidden: "true", textContent: "‸" }),
        el("q", { textContent: text }),
        el("small", { textContent: `${li.firstChild!.textContent}, line ${o.line + 1}. Show where it was said` }));
      b.addEventListener("click", () => {
        rows.forEach((x) => x.classList.remove("now"));
        li.classList.add("now");
        li.focus({ preventScroll: true });
        li.scrollIntoView({ block: "center" });
      });
      const item = el("li", {}, b);
      item.style.setProperty("--i", String(i));
      return item;
    });
  const alerts = list("alert");
  const minor = list("minor");
  const n = alerts.length;
  $("#findings").replaceChildren(
    el("p", { className: "verdict", textContent: n ? `${n} important ${n === 1 ? "thing looks" : "things look"} missing` : minor.length ? "No red alerts, but some lines are not mentioned" : "No gaps found" }),
    ...(n ? [el("ul", { className: "slips in" }, ...alerts)] : [el("p", { textContent: "That is not proof the note is complete. Unsaid misses most omissions." })]),
    ...(minor.length ? [el("details", { open: !n }, el("summary", { textContent: `Also not mentioned (${minor.length})` }), el("ul", { className: "slips" }, ...minor))] : []),
  );
}

function runLive(transcript: string, note: string) {
  sheets.hidden = true; // never leave the last result next to a new message
  const problem = inputProblem(transcript, note);
  if (problem) return void status(problem);
  const id = ++job;
  check.disabled = true;
  status("Starting…");
  const fail = (message: string) => {
    if (id !== job) return;
    check.disabled = false;
    status(message);
  };
  worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.onerror = () => {
    worker = null;
    fail("This browser could not run the models. Try a recent version of Chrome, Edge, Firefox or Safari on a computer.");
  };
  const t = performance.now();
  worker.onmessage = ({ data }) => {
    if ((data.id ?? id) !== job) return; // left over from a visit the reader has moved away from
    if (data.type === "download") status(`Downloading the models: ${Math.round(data.got / 1e6)} of ${Math.round(data.total / 1e6)} MB`);
    else if (data.type === "progress") status(`Checking line ${data.done} of ${data.of}`);
    else if (data.type === "error") fail(data.message);
    else {
      check.disabled = false;
      showVisit(transcript);
      showNote(note);
      sheets.hidden = false;
      show(data.result);
      status(`Checked ${data.result.lines_checked} lines on this device in ${((performance.now() - t) / 1000).toFixed(0)} seconds.`);
    }
  };
  worker.postMessage({ id, transcript, note });
}

for (const s of [...samples, { id: OWN, title: "Your own", blurb: "Paste a visit and note" }]) {
  const b = el("button", { type: "button" }, el("b", { textContent: s.title }), el("small", { textContent: s.blurb }));
  b.dataset.id = s.id;
  b.addEventListener("click", () => choose(s.id));
  $(".visits").append(b);
}
check.addEventListener("click", () => {
  if (current === OWN) return runLive($<HTMLTextAreaElement>("#own-visit").value, $<HTMLTextAreaElement>("#own-note").value);
  show((saved as Record<string, Result>)[current]);
  status("Saved output from the same models that run on your own text. These samples are clearer than most real visits.");
});
renderReport(report, comparison, $("#results"), $("#limits"), el);
choose(current);
