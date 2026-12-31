declare class CloseWatcher extends EventTarget {
  destroy(): void;
}

declare module "hls.js/light" {
  import Hls from "hls.js";

  export * from "hls.js";
  export default Hls;
}
