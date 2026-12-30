// Drawing only: the list, the previews and the per-gate numbers.
export const $ = (id) => document.getElementById(id);

export const blobUrl = (bytes) => URL.createObjectURL(new Blob([bytes], { type: "image/png" }));

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

// "at most 32" -> "≤ 32": the bound needs no words.
const bound = (text) => String(text).replace(/at most /g, "≤ ").replace(/at least /g, "≥ ");

const tone = (failed) => (failed ? "is-danger" : "is-success");
const label = (r) => (r.exit === 0 ? "PASS" : r.exit === 1 ? "FAIL" : "ERROR");

export function drawList(images, selected, pick) {
  const items = images.map((image) => {
    const button = document.createElement("button");
    button.className = image.id === selected ? "card is-on" : "card";
    const picture = new Image();
    picture.src = image.url ??= blobUrl(image.bytes);
    picture.alt = "";
    const r = image.result;
    button.append(picture, element("span", image.name),
      element("strong", r ? label(r) : "…", r && `pill ${tone(r.exit)}`));
    button.setAttribute("aria-current", String(image.id === selected));
    button.onclick = () => pick(image.id);
    const item = document.createElement("li");
    item.append(button);
    return item;
  });
  $("list").replaceChildren(...items);
  const done = images.filter((i) => i.result && i.result.exit !== 2);
  const passed = done.filter((i) => i.result.exit === 0).length;
  $("summary").textContent = images.length
    ? `✓ ${passed}/${done.length}`
    : "∅ Empty";
}

const load = (src) => new Promise((resolve) => {
  const picture = new Image();
  picture.onload = () => resolve(picture);
  picture.onerror = () => resolve(null);
  picture.src = src;
});

let drawing = 0;

export async function drawDetail(image) {
  $("detail").hidden = !image?.result;
  if (!image?.result) return;
  const turn = ++drawing;
  const r = image.result;
  $("name").textContent = image.name;
  $("verdicttext").textContent = r.error ?? `${label(r)} - ${r.style}, ${r.width}x${r.height}`;
  $("verdict").className = `list-row ${tone(r.exit)}`;
  $("checks").replaceChildren(...(r.checks ?? []).map((c) => {
    const row = element("div", "", "check");
    row.append(element("strong", `${c.ok ? "✓" : "✗"} ${c.codes[0] ?? c.gate}`, `pill ${tone(!c.ok)}`),
      element("div", `${c.measured} · ${bound(c.required)}`));
    return row;
  }));
  $("swatches").replaceChildren(...(r.colours ?? []).map((colour) => {
    const chip = element("span", "");
    chip.style.background = colour;
    chip.title = colour;
    return chip;
  }));
  const picture = await load(image.url ??= blobUrl(image.bytes));
  const mask = $("overlay").checked && r.overlay
    ? await load(`data:image/png;base64,${r.overlay}`) : null;
  if (turn !== drawing || !picture) return;
  // Small art is enlarged by whole pixels so marks stay crisp.
  const zoom = Math.max(1, Math.floor(512 / Math.max(picture.width, picture.height)));
  for (const canvas of $("previews").querySelectorAll("canvas")) {
    canvas.width = picture.width * zoom;
    canvas.height = picture.height * zoom;
    const context = canvas.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.drawImage(picture, 0, 0, canvas.width, canvas.height);
    if (mask) context.drawImage(mask, 0, 0, canvas.width, canvas.height);
  }
}
