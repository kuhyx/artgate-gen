// The text to paste into an image generator. The first line is the prompt itself.
export const promptText = (target, subject) =>
  `${target.style}, ${subject}\n\nNegative: ${target.negative}\nRender size: ${target.render}`;
