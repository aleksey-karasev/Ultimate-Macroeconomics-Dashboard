import type { FrontendRenderer } from "@streamlit/component-v2-lib";
import { createGraph } from "./graph";
import { dollars, pair, type Flow, type NetworkData } from "./types";

type State = {
  selection: { year: number; country?: string; source?: string; target?: string };
};

const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

const render: FrontendRenderer<State, NetworkData> = ({ parentElement, data, setTriggerValue }) => {
  const { frames, names, theme } = data;
  const root = parentElement.querySelector<HTMLElement>(".network")!;
  const get = <T extends HTMLElement = HTMLElement>(id: string) => root.querySelector<T>(`#${id}`)!;
  const text = (id: string, value: string | number) => { get(id).textContent = String(value); };
  for (const [key, color] of Object.entries(theme)) root.style.setProperty(`--${key}`, color);

  const slider = get<HTMLInputElement>("year");
  const play = get<HTMLButtonElement>("play");
  const connections = get<HTMLInputElement>("connections");
  const last = frames.length - 1;
  slider.max = String(last);
  slider.disabled = play.disabled = last === 0;
  text("first", frames[0].year);
  text("last", frames[last].year);
  text("measure", data.exports ? "Total exports" : "Total imports");
  text("focus", names[frames[0].nodes[0].code]);

  let index = frames.findIndex(frame => frame.year === data.year);
  let selected = data.selected;
  let timer: number | undefined;

  function stop() {
    window.clearInterval(timer);
    timer = undefined;
    text("play", "▶ Play");
  }

  // Only commit on a deliberate selection, scrubbing release, or playback stop.
  function commit(flow: Flow = selected, country?: string) {
    stop();
    const year = frames[index].year;
    setTriggerValue("selection", country
      ? { year, country }
      : { year, source: flow.source, target: flow.target });
  }

  const graph = createGraph(root, data, code => commit(selected, code), flow => commit(flow));
  function show(next: number) {
    index = next;
    const frame = frames[index];
    const focus = frame.nodes[0];
    const context = connections.checked ? frame.context : [];
    selected = [...frame.links, ...context].find(edge => pair(edge) === pair(selected)) ?? frame.links[0];
    slider.value = String(index);
    slider.setAttribute("aria-valuetext", String(frame.year));
    text("current", frame.year);
    text("total", dollars(data.exports ? focus.exports : focus.imports));
    text("partners", frame.partners);
    text("reach", percent(data.exports ? focus.out_reach : focus.in_reach));
    text("concentration", percent(frame.top_five_share));
    text("coverage", `${frame.reporters} reporting exporters worldwide in ${frame.year}`);
    text("pair", pair(selected));
    text("amount", dollars(selected.value));
    text("from", `From ${names[selected.source]}`);
    text("to", `To ${names[selected.target]}`);
    graph.draw(frame, context, selected);
  }

  slider.oninput = () => { stop(); show(slider.valueAsNumber); };
  slider.onchange = () => commit();
  connections.onchange = () => {
    const previous = selected;
    show(index);
    if (previous !== selected) commit();
  };
  play.onclick = () => {
    if (timer !== undefined) return commit();
    if (index === last) show(0);
    text("play", "Ⅱ Pause");
    timer = window.setInterval(() => {
      show(index + 1);
      if (index === last) commit();
    }, 1400);
  };
  show(index);
  return () => {
    stop();
    graph.destroy();
  };
};

export default render;
