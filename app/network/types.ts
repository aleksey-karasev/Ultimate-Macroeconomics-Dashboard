// Mirrors the small, filtered frames sent by pages/trade_network.py.
export interface Economy {
  code: string;
  exports: number;
  imports: number;
  out_reach: number;
  in_reach: number;
  community: string;
}

export interface Flow {
  source: string;
  target: string;
  value: number;
}

export interface Frame {
  year: number;
  nodes: Economy[];
  links: Flow[];
  context: Flow[];
  partners: number;
  reporters: number;
  top_five_share: number;
}

export interface NetworkData {
  frames: Frame[];
  year: number;
  selected: Flow;
  exports: boolean;
  communities: boolean;
  names: Record<string, string>;
  regions: Record<string, string>;
  colors: string[];
  theme: Record<"accent" | "background" | "text" | "muted" | "highlight", string>;
}

export const dollars = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  notation: "compact",
  maximumSignificantDigits: 4,
}).format;

export const pair = (flow: Flow) => `${flow.source} → ${flow.target}`;
