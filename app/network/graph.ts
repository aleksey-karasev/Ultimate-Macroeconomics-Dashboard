import * as d3 from "d3";
import { dollars, pair, type Economy, type Flow, type Frame, type NetworkData } from "./types";

interface Point extends d3.SimulationNodeDatum {
  economy: Economy;
  radius: number;
  x: number;
  y: number;
  slot: number;
}

interface Edge {
  flow: Flow;
  start: Point;
  end: Point;
  indirect: boolean;
}

// Clip arrows at the node rims. Bow partner links away from the focal economy.
function path({ start, end, indirect }: Edge): string {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const bend = indirect ? (start.x * end.y > start.y * end.x ? 0.32 : -0.32) : 0;
  const cx = (start.x + end.x) / 2 + bend * dy;
  const cy = (start.y + end.y) / 2 - bend * dx;
  function rim(node: Point, gap: number) {
    const angle = Math.atan2(cy - node.y, cx - node.x);
    const r = node.radius + gap;
    return `${node.x + r * Math.cos(angle)},${node.y + r * Math.sin(angle)}`;
  }
  return `M${rim(start, 3)} Q${cx},${cy} ${rim(end, 5)}`;
}

function activate(event: KeyboardEvent) {
  if (event.key === " " || event.key === "Enter") {
    event.preventDefault();
    (event.currentTarget as SVGGElement).dispatchEvent(new MouseEvent("click"));
  }
}

export function createGraph(
  root: HTMLElement,
  data: NetworkData,
  onCountry: (code: string) => void,
  onFlow: (flow: Flow) => void,
) {
  const { names, regions, theme, communities } = data;
  const map = root.querySelector<HTMLElement>(".map")!;
  const tip = root.querySelector<HTMLElement>("#tip")!;
  const canvas = root.querySelector<SVGSVGElement>("#canvas")!;
  const svg = d3.select(canvas);
  const viewport = svg.select<SVGGElement>("#viewport");
  const nodes = viewport.select<SVGGElement>("#nodes");
  const edges = viewport.select<SVGGElement>("#edges");
  const legend = d3.select(map).select("#legend");
  const group = (e: Economy) => communities ? `${e.community} community` : regions[e.code];
  const palette = d3.scaleOrdinal<string, string>(data.colors);
  if (!communities) palette.domain([...new Set(Object.values(regions))].sort());

  function tooltip(event: MouseEvent, label: string) {
    tip.textContent = label;
    tip.hidden = false;
    const [x, y] = d3.pointer(event, map);
    tip.style.left = `${Math.max(4, Math.min(x + 12, map.clientWidth - tip.offsetWidth - 4))}px`;
    tip.style.top = `${Math.max(4, y - tip.offsetHeight - 12)}px`;
  }
  const hide = () => { tip.hidden = true; };

  const zoom = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.6, 4])
    .on("zoom", (event: d3.D3ZoomEvent<SVGSVGElement, unknown>) => {
      hide();
      viewport.attr("transform", event.transform.toString());
    });
  svg.call(zoom).on("dblclick.zoom", null);
  root.querySelector<HTMLButtonElement>("#in")!.onclick = () => svg.call(zoom.scaleBy, 1.25);
  root.querySelector<HTMLButtonElement>("#out")!.onclick = () => svg.call(zoom.scaleBy, 0.8);

  const simulation = d3.forceSimulation<Point>().stop()
    .force("spacing", d3.forceCollide<Point>(p => p.radius + 9).iterations(3))
    .alphaDecay(0.1);
  const angle = (p: Point) => (p.slot - 1) * 2 * Math.PI / (simulation.nodes().length - 1) - Math.PI / 2;
  function layout() {
    // A wide, evenly spaced orbit makes individual arrows easy to follow.
    const compact = simulation.nodes().length > 15;
    if (!canvas.clientWidth) return;
    const scale = Math.max(1, (compact ? 500 : 360) / canvas.clientWidth);
    const width = canvas.clientWidth * scale;
    const height = canvas.clientHeight * scale;
    svg.attr("viewBox", `${-width / 2} ${-height / 2} ${width} ${height}`);
    svg.classed("compact", width < 530 || simulation.nodes().length > 11);
    const x = (p: Point) => p.slot ? Math.cos(angle(p)) * (width / 2 - 60) * 0.89 : 0;
    const y = (p: Point) => p.slot ? Math.sin(angle(p)) * (height / 2 - 56) : 0;
    simulation
      .force("x", d3.forceX<Point>(x).strength(0.32))
      .force("y", d3.forceY<Point>(y).strength(0.32))
      .alpha(0.9).restart();
  }
  function reset() {
    svg.call(zoom.transform, d3.zoomIdentity);
    for (const point of simulation.nodes()) point.fx = point.fy = null;
    layout();
  }
  root.querySelector<HTMLButtonElement>("#reset")!.onclick = reset;
  let lastWidth = canvas.clientWidth;
  const observer = new ResizeObserver(() => {
    if (canvas.clientWidth !== lastWidth) {
      lastWidth = canvas.clientWidth;
      reset();
    }
  });
  observer.observe(canvas);

  const drag = d3.drag<SVGGElement, Point>().clickDistance(4)
    .on("drag", (event: d3.D3DragEvent<SVGGElement, Point, Point>, p) => {
      hide();
      p.fx = event.x;
      p.fy = event.y;
      simulation.alpha(0.32).restart();
    });

  function draw(frame: Frame, context: Flow[], selected: Flow) {
    hide();
    const focus = frame.nodes[0];
    const groups = [...new Set(frame.nodes.map(group))].sort();
    if (communities) palette.domain(groups);
    const entries = legend.selectAll<HTMLSpanElement, string>("span").data(groups)
      .join(enter => {
        const entry = enter.append("span");
        entry.append("i");
        entry.append("b").style("font-weight", "inherit");
        return entry;
      });
    entries.select("i").style("background-color", g => palette(g));
    entries.select("b").text(g => g);

    // Retain each partner's slot, position and any user pin across years.
    const previous = nodes.selectAll<SVGGElement, Point>(".node").data();
    const old = new Map(previous.map(p => [p.economy.code, p]));
    if (previous[0]?.economy.code !== focus.code) {
      old.clear();
      svg.call(zoom.transform, d3.zoomIdentity);
    }
    const used = new Set(frame.nodes.map(e => old.get(e.code)?.slot));
    const available = frame.nodes.map((_, i) => i).filter(i => !used.has(i));
    const volume = (e: Economy) => e.imports + e.exports;
    const radius = d3.scaleSqrt([0, d3.max(frame.nodes, volume)!], [17, 31]);
    const points = frame.nodes.map((economy): Point => {
      const last = old.get(economy.code);
      const slot = last && last.slot < frame.nodes.length ? last.slot : available.shift()!;
      return {
        x: 0, y: 0, ...last, slot, economy,
        radius: slot === 0 ? 36 : radius(volume(economy)),
      };
    });
    simulation.nodes(points);
    const byCode = new Map(points.map(p => [p.economy.code, p]));
    const flows = [...context, ...frame.links].map((flow): Edge => ({
      flow, start: byCode.get(flow.source)!, end: byCode.get(flow.target)!,
      indirect: context.includes(flow),
    }));
    const weight = d3.scaleSqrt([0, frame.links[0].value], [1, 6]).clamp(true);
    const linkLabel = ({ flow }: Edge) => `${names[flow.source]} → ${names[flow.target]} · ${dollars(flow.value)}`;
    const links = edges.selectAll<SVGGElement, Edge>(".edge").data(flows, d => pair(d.flow))
      .join(enter => {
        const link = enter.append("g").attr("class", "edge").attr("fill", "none")
          .attr("role", "button").attr("tabindex", 0);
        link.append("path").attr("class", "hit").attr("stroke", "transparent").attr("stroke-width", 14);
        link.append("path").attr("class", "flow").attr("marker-end", "url(#arrow)");
        return link;
      })
      .classed("indirect", d => d.indirect)
      .attr("aria-label", linkLabel)
      .attr("aria-pressed", d => d.flow === selected)
      .on("mousemove", (event, d) => tooltip(event, linkLabel(d)))
      .on("mouseleave", hide).on("keydown", activate)
      .on("click", (_, d) => onFlow(d.flow));
    const hit = links.select(".hit");
    const arrows = links.select(".flow")
      .attr("stroke-width", d => d.indirect ? 1.5 : weight(d.flow.value))
      .attr("stroke", d => d.flow === selected ? theme.highlight : d.indirect ? theme.muted : theme.accent)
      .attr("opacity", d => d.flow === selected ? 1 : d.indirect ? 0.32 : 0.7);

    const reported = (value: number) => value ? dollars(value) : "unavailable";
    const nodeLabel = ({ economy: e }: Point) =>
      `${names[e.code]} · ${group(e)}\nExports ${reported(e.exports)} · Imports ${reported(e.imports)}`;
    const countries = nodes.selectAll<SVGGElement, Point>(".node").data(points, p => p.economy.code)
      .join(enter => {
        const node = enter.append("g").attr("class", "node").attr("role", "button").attr("tabindex", 0);
        node.append("circle");
        node.append("text").attr("dy", "0.35em");
        node.append("text").attr("class", "name");
        return node;
      })
      .attr("aria-label", nodeLabel)
      .attr("data-code", p => p.economy.code)
      .on("mousemove", (event, p) => tooltip(event, nodeLabel(p)))
      .on("mouseleave", hide).on("keydown", activate)
      .on("click", (_, p) => onCountry(p.economy.code))
      .call(drag);
    countries.select("circle")
      .attr("r", p => p.radius)
      .attr("stroke-width", p => p.slot ? 2 : 4)
      .attr("stroke", p => palette(group(p.economy)))
      .attr("fill", p => d3.interpolateRgb(theme.background, palette(group(p.economy)))(p.slot ? 0.18 : 0.4));
    countries.select("text").text(p => p.economy.code);
    countries.select(".name")
      .attr("y", p => Math.sin(angle(p)) < 0 ? -p.radius - 9 : p.radius + 16)
      .text(p => p.slot && names[p.economy.code].length < 17 ? names[p.economy.code] : "");
    simulation.on("tick", () => {
      countries.attr("transform", p => `translate(${p.x},${p.y})`);
      hit.attr("d", path);
      arrows.attr("d", path);
    });
    layout();
  }
  return {
    draw,
    destroy() {
      simulation.stop();
      observer.disconnect();
      svg.on(".zoom", null);
    },
  };
}
