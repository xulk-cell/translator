// ==UserScript==
// @name         视频实时翻译字幕
// @namespace    https://github.com/translate-subtitle
// @version      0.1.0
// @description  实时翻译日语视频语音为中文简体字幕
// @author       translate-subtitle
// @match        *://*/*
// @grant        none
// @run-at       document-idle
// ==/UserScript==

/**
 * 浏览器实时视频翻译字幕 - 油猴脚本
 * 捕获网页 <video> 音频，通过 WebSocket 发送到本地服务，
 * 接收中文翻译并渲染为字幕覆盖层。
 */

const WS_URL = "ws://127.0.0.1:8765";
const SUBTITLE_DURATION_MS = 3000; // 字幕保留时间
const RECONNECT_BASE_DELAY_MS = 1000;
const RECONNECT_MAX_DELAY_MS = 30000;

// ========== 字幕覆盖层 ==========

class SubtitleOverlay {
  private container: HTMLDivElement;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    this.container = document.createElement("div");
    this.container.id = "translate-subtitle-overlay";
    this.container.style.cssText = `
      position: fixed;
      bottom: 60px;
      left: 50%;
      transform: translateX(-50%);
      max-width: 80%;
      padding: 12px 24px;
      background: rgba(0, 0, 0, 0.75);
      color: #ffffff;
      font-size: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.6;
      border-radius: 10px;
      text-align: center;
      z-index: 2147483647;
      pointer-events: none;
      opacity: 0;
      transition: opacity 300ms ease;
      backdrop-filter: blur(6px);
      -webkit-backdrop-filter: blur(6px);
      white-space: pre-wrap;
      word-break: break-word;
    `;
    document.body.appendChild(this.container);
  }

  /** 显示字幕，SUBTITLE_DURATION_MS 后自动渐隐 */
  show(text: string): void {
    this.container.textContent = text;
    this.container.style.opacity = "1";

    if (this.timer) {
      clearTimeout(this.timer);
    }
    this.timer = setTimeout(() => {
      this.container.style.opacity = "0";
    }, SUBTITLE_DURATION_MS);
  }

  /** 立即隐藏字幕 */
  hide(): void {
    this.container.style.opacity = "0";
    if (this.timer) {
      clearTimeout(this.timer);
    }
  }

  /** 移除覆盖层 DOM */
  destroy(): void {
    this.container.remove();
  }
}

// ========== 浮动控制按钮 ==========

class FloatingButton {
  private button: HTMLButtonElement;
  private isActive = false;
  private onToggle: ((active: boolean) => void) | null = null;

  constructor() {
    this.button = document.createElement("button");
    this.button.id = "translate-subtitle-btn";
    this.button.textContent = "字幕";
    this.button.style.cssText = `
      position: fixed;
      top: 50%;
      right: 12px;
      transform: translateY(-50%);
      width: 44px;
      height: 44px;
      border-radius: 50%;
      border: none;
      background: rgba(0, 0, 0, 0.6);
      color: #ffffff;
      font-size: 12px;
      cursor: pointer;
      z-index: 2147483647;
      backdrop-filter: blur(4px);
      -webkit-backdrop-filter: blur(4px);
      transition: background 200ms ease;
      line-height: 44px;
      text-align: center;
      padding: 0;
    `;
    this.button.addEventListener("click", () => {
      this.isActive = !this.isActive;
      this.updateStyle();
      this.onToggle?.(this.isActive);
    });
    document.body.appendChild(this.button);
  }

  private updateStyle(): void {
    if (this.isActive) {
      this.button.style.background = "rgba(76, 175, 80, 0.8)";
      this.button.textContent = "ON";
    } else {
      this.button.style.background = "rgba(0, 0, 0, 0.6)";
      this.button.textContent = "字幕";
    }
  }

  setToggleHandler(handler: (active: boolean) => void): void {
    this.onToggle = handler;
  }

  destroy(): void {
    this.button.remove();
  }
}

// ========== 音频捕获 ==========

class AudioCapture {
  private audioContext: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private ws: WebSocket | null = null;
  private video: HTMLVideoElement | null = null;

  setWebSocket(ws: WebSocket): void {
    this.ws = ws;
  }

  /** 查找页面中的视频元素 */
  findVideo(): HTMLVideoElement | null {
    const videos = document.querySelectorAll("video");
    for (const v of videos) {
      if (!v.paused && v.readyState >= 2) {
        return v;
      }
    }
    // 如果没有正在播放的，返回第一个
    if (videos.length > 0) {
      return videos[0];
    }
    return null;
  }

  /** 开始捕获音频 */
  async start(video?: HTMLVideoElement): Promise<void> {
    const v = video || this.findVideo();
    if (!v) {
      console.warn("[字幕翻译] 未找到视频元素");
      return;
    }
    this.video = v;

    // 创建 AudioContext（16kHz 单声道）
    this.audioContext = new AudioContext({ sampleRate: 16000 });

    // 从视频获取音频流
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const stream = (v as any).captureStream() as MediaStream;
    const audioTrack = stream.getAudioTracks()[0];
    if (!audioTrack) {
      // 视频没有音轨，创建静默流
      console.warn("[字幕翻译] 视频无音轨");
      return;
    }

    this.sourceNode = this.audioContext.createMediaStreamSource(stream);

    // ScriptProcessor 提取 PCM 数据
    this.processorNode = this.audioContext.createScriptProcessor(4096, 1, 1);
    this.processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        return;
      }
      const inputData = event.inputBuffer.getChannelData(0);
      // Float32 → Int16 PCM
      const pcm = new Int16Array(inputData.length);
      for (let i = 0; i < inputData.length; i++) {
        const sample = Math.max(-1, Math.min(1, inputData[i]));
        pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
      }
      this.ws.send(pcm.buffer);
    };

    this.sourceNode.connect(this.processorNode);
    this.processorNode.connect(this.audioContext.destination);

    console.log("[字幕翻译] 音频捕获已启动");
  }

  /** 停止捕获 */
  stop(): void {
    if (this.processorNode) {
      this.processorNode.disconnect();
      this.processorNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.audioContext) {
      this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
    console.log("[字幕翻译] 音频捕获已停止");
  }
}

// ========== WebSocket 客户端 ==========

class SubtitleClient {
  private ws: WebSocket | null = null;
  private overlay: SubtitleOverlay;
  private audioCapture: AudioCapture;
  private reconnectDelay = RECONNECT_BASE_DELAY_MS;
  private shouldReconnect = false;

  constructor(overlay: SubtitleOverlay, audioCapture: AudioCapture) {
    this.overlay = overlay;
    this.audioCapture = audioCapture;
  }

  /** 连接 WebSocket */
  connect(): void {
    this.shouldReconnect = true;
    this.doConnect();
  }

  private doConnect(): void {
    if (!this.shouldReconnect) return;

    this.ws = new WebSocket(WS_URL);
    this.audioCapture.setWebSocket(this.ws);

    this.ws.onopen = () => {
      console.log("[字幕翻译] WebSocket 已连接");
      this.reconnectDelay = RECONNECT_BASE_DELAY_MS;
    };

    this.ws.onmessage = (event: MessageEvent) => {
      if (typeof event.data === "string") {
        this.overlay.show(event.data);
      }
    };

    this.ws.onclose = () => {
      console.log("[字幕翻译] WebSocket 已断开");
      if (this.shouldReconnect) {
        this.scheduleReconnect();
      }
    };

    this.ws.onerror = () => {
      // onclose 会在 onerror 后触发，由 onclose 处理重连
    };
  }

  private scheduleReconnect(): void {
    console.log(
      `[字幕翻译] ${this.reconnectDelay / 1000}s 后重连...`
    );
    setTimeout(() => {
      this.doConnect();
      this.reconnectDelay = Math.min(
        this.reconnectDelay * 2,
        RECONNECT_MAX_DELAY_MS
      );
    }, this.reconnectDelay);
  }

  /** 断开连接 */
  disconnect(): void {
    this.shouldReconnect = false;
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

// ========== 主入口 ==========

(function main() {
  // 避免重复注入
  if (document.getElementById("translate-subtitle-overlay")) {
    return;
  }

  const overlay = new SubtitleOverlay();
  const audioCapture = new AudioCapture();
  const client = new SubtitleClient(overlay, audioCapture);
  const button = new FloatingButton();

  button.setToggleHandler(async (active: boolean) => {
    if (active) {
      client.connect();
      await audioCapture.start();
    } else {
      audioCapture.stop();
      client.disconnect();
      overlay.hide();
    }
  });
})();
