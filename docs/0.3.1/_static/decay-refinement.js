"use strict";

document.addEventListener("DOMContentLoaded", () => {
  const figure = document.getElementById("decay-refinement");
  if (!figure) return;
  const select = figure.querySelector("select");
  const plot = figure.querySelector(".decay-plot");
  const series = plot.querySelector(".decay-series");
  const output = figure.querySelector("output");
  const height = 236;

  function draw() {
    const width = plot.clientWidth;
    if (!width) return;
    const steps = Number(select.value);
    const left = 37;
    const right = width - 15;
    const top = 28;
    const bottom = height - 40;
    const x = t => left + t * (right - left);
    const y = value => top + (1 - value) / 0.7 * (bottom - top);
    const svg = document.createDocumentFragment();

    function add(name, attributes, label) {
      const element = document.createElementNS("http://www.w3.org/2000/svg", name);
      for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
      if (label !== undefined) element.textContent = label;
      svg.append(element);
    }

    plot.setAttribute("viewBox", `0 0 ${width} ${height}`);
    for (const tick of [0.4, 0.6, 0.8, 1]) {
      add("line", {x1: left, x2: right, y1: y(tick), y2: y(tick), class: "decay-grid"});
      add("text", {x: left - 7, y: y(tick) + 4, "text-anchor": "end"}, tick.toFixed(1));
    }
    add("path", {d: `M ${left} ${top} V ${bottom} H ${right}`, class: "decay-axis"});
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      add("line", {x1: x(tick), x2: x(tick), y1: bottom, y2: bottom + 4, class: "decay-axis"});
      add("text", {x: x(tick), y: bottom + 18, "text-anchor": "middle"}, tick);
    }
    add("text", {x: left, y: 13}, "State y");
    add("text", {x: (left + right) / 2, y: height - 2, "text-anchor": "middle"}, "Time t");

    const exact = Array.from({length: 101}, (_, i) => `${x(i/100)},${y(Math.exp(-i/100))}`);
    add("polyline", {points: exact.join(" "), class: "decay-exact"});
    const nodes = [];
    let state = 1;
    for (let i = 0; i <= steps; i++) {
      if (i > 0) state /= 1 + 1 / steps;
      nodes.push([x(i / steps), y(state)]);
    }
    add("polyline", {points: nodes.map(point => point.join(",")).join(" "), class: "decay-discrete"});
    for (const [cx, cy] of nodes) add("circle", {cx, cy, r: 2.7, class: "decay-node"});
    series.replaceChildren(svg);

    const error = Math.abs(state - Math.exp(-1));
    const reading = `Step size ${1 / steps} · Endpoint ${state.toFixed(6)} · Absolute error ${error.toFixed(6)}`;
    if (output.textContent !== reading) output.textContent = reading;
  }

  figure.hidden = false;
  select.addEventListener("change", draw);
  if ("ResizeObserver" in window) new ResizeObserver(draw).observe(plot);
  else window.addEventListener("resize", draw);
  draw();
});
