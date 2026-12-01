import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AudioWaveform,
  BookText,
  Check,
  Copy,
  Globe,
  History,
  Mic,
  Plus,
  ShieldCheck,
  Sparkles,
  Volume2,
  X,
} from "lucide-react";
import {
  HotkeyRecorder,
  SettingList,
  SettingRow,
  SettingSection,
} from "@/components/settings/SettingsPrimitives";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

type NavTab = "voice" | "hotwords" | "history";

interface AppConfig {
  trigger_mode: "toggle" | "hold";
  hotkey: string;
  toggle_hotkey: string;
  hold_hotkey: string;
  streaming_preview: boolean;
  hud_position: "bottom" | "top";
  language: string;
  save_corpus: boolean;
  target_dbfs: number;
  floor_dbfs: number;
}

interface StatusResponse {
  status: string;
  model: string;
  device: string;
  dtype: string;
  port: number;
  uptime_s: number;
  config: AppConfig;
  context: {
    prefix: string;
    words: string[];
    raw: string;
  };
}

interface HistoryItem {
  id: string;
  timestamp: string;
  duration_s: number;
  text: string;
  latency_ms?: { infer_ms?: number; total_ms?: number };
  voiced_rms_dbfs?: number | null;
  gain_db?: number | null;
  language?: string;
}

interface PermissionState {
  mic: boolean;
  accessibility: boolean;
  inputMonitoring: boolean;
}

declare global {
  interface Window {
    voiceDictateBridge?: {
      permissions?: PermissionState;
      openSettings?: (pane: "mic" | "accessibility" | "input") => void;
      recheckPermissions?: () => void;
      startDrag?: () => void;
      configUpdated?: () => void;
    };
  }
}

const LANGUAGE_OPTIONS = [
  { value: "Chinese", label: "中文 / 中英混说" },
  { value: "__auto__", label: "自动检测" },
  { value: "English", label: "English" },
  { value: "Cantonese", label: "粤语" },
  { value: "Japanese", label: "日本語" },
  { value: "Korean", label: "한국어" },
];

const HERO_DEMOS = [
  "Hello 你好",
  "小声说话也能清晰识别",
  "边说边显示 · 自动纠错",
];

const WAVE_BARS = [
  { h: 10, dur: "0.95s", delay: "0.00s" },
  { h: 18, dur: "1.15s", delay: "0.12s" },
  { h: 26, dur: "0.85s", delay: "0.24s" },
  { h: 16, dur: "1.25s", delay: "0.08s" },
  { h: 28, dur: "0.90s", delay: "0.32s" },
  { h: 20, dur: "1.10s", delay: "0.18s" },
  { h: 14, dur: "1.00s", delay: "0.40s" },
  { h: 22, dur: "0.88s", delay: "0.06s" },
  { h: 12, dur: "1.20s", delay: "0.28s" },
];

function VoiceWaveHero({ targetDbfs }: { targetDbfs: number }) {
  const [phraseIdx, setPhraseIdx] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setPhraseIdx((i) => (i + 1) % HERO_DEMOS.length);
    }, 2800);
    return () => window.clearInterval(id);
  }, []);

  return (
    <section className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#1E2026] p-5 shadow-[0_1px_0_rgba(255,255,255,0.03)_inset]">
      <div className="mb-4 grid grid-cols-[1fr_auto_1fr] items-center gap-4 rounded-xl border border-white/[0.06] bg-[#141519] px-5 py-4">
        <div className="flex h-7 items-center justify-end gap-[3.5px]">
          {WAVE_BARS.map((bar, idx) => (
            <span
              key={idx}
              className="animate-voice-bar w-[2.5px] rounded-full bg-emerald-400/80"
              style={
                {
                  height: `${bar.h}px`,
                  "--wave-dur": bar.dur,
                  "--wave-delay": bar.delay,
                } as React.CSSProperties
              }
            />
          ))}
        </div>

        <div className="animate-mic-breath flex h-10 w-10 items-center justify-center rounded-full bg-white/[0.08] ring-1 ring-white/15">
          <Mic className="h-4 w-4 text-white/95" />
        </div>

        <div className="flex items-center justify-start">
          <span
            key={phraseIdx}
            className="inline-block text-[13px] font-medium tracking-wide text-white/85 transition-opacity duration-300"
          >
            {HERO_DEMOS[phraseIdx]}
          </span>
        </div>
      </div>

      <div className="space-y-2.5 text-[12px] text-white/75">
        <div className="flex items-center gap-2.5">
          <Sparkles className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          <span>语音实时转写到光标处，结合完整语境自动纠正错字</span>
        </div>
        <div className="flex items-center gap-2.5">
          <Volume2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          <span>小声说话友好，低音量人声自动增益至 {targetDbfs} dBFS</span>
        </div>
        <div className="flex items-center gap-2.5">
          <Globe className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          <span>支持中文、英文及中英混说，纯本机离线推理</span>
        </div>
      </div>
    </section>
  );
}

export default function App() {
  const [tab, setTab] = useState<NavTab>("voice");
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [prefix, setPrefix] = useState("");
  const [words, setWords] = useState<string[]>([]);
  const [newWord, setNewWord] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [savingMsg, setSavingMsg] = useState<string | null>(null);
  const [contextMsg, setContextMsg] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [perms, setPerms] = useState<PermissionState | null>(
    () => window.voiceDictateBridge?.permissions ?? null
  );

  const flashSaved = (msg: string) => {
    setSavingMsg(msg);
    window.setTimeout(() => setSavingMsg((cur) => (cur === msg ? null : cur)), 1800);
  };

  const fetchAll = useCallback(async () => {
    try {
      const [sRes, hRes] = await Promise.all([fetch("/api/status"), fetch("/api/history?limit=25")]);
      if (!sRes.ok) throw new Error(`HTTP ${sRes.status}`);
      const sData: StatusResponse = await sRes.json();
      setStatus(sData);
      setConfig(sData.config);
      setPrefix(sData.context.prefix);
      setWords(sData.context.words);
      if (hRes.ok) {
        const hData = await hRes.json();
        setHistory(hData.items ?? []);
      }
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "连接服务失败");
    }
  }, []);

  useEffect(() => {
    fetchAll();
    const onFocus = () => fetchAll();
    window.addEventListener("focus", onFocus);
    const timer = window.setInterval(() => {
      if (window.voiceDictateBridge?.permissions) {
        setPerms({ ...window.voiceDictateBridge.permissions });
      }
    }, 1500);
    return () => {
      window.removeEventListener("focus", onFocus);
      window.clearInterval(timer);
    };
  }, [fetchAll]);

  const patchConfig = async (patch: Partial<AppConfig>) => {
    if (!config) return;
    const optimistic = { ...config, ...patch };
    setConfig(optimistic);
    try {
      const res = await fetch("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const next: AppConfig = await res.json();
      setConfig(next);
      window.voiceDictateBridge?.configUpdated?.();
      flashSaved("已保存");
    } catch {
      flashSaved("保存失败");
    }
  };

  const saveContext = async (nextPrefix: string, nextWords: string[]) => {
    try {
      const res = await fetch("/api/context", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prefix: nextPrefix, words: nextWords }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const saved = await res.json();
      setPrefix(saved.prefix);
      setWords(saved.words);
      setContextMsg("已热重载生效");
      window.setTimeout(() => setContextMsg(null), 2000);
    } catch {
      setContextMsg("保存失败");
    }
  };

  const handleAddWord = () => {
    const tokens = newWord
      .split(/[,，\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!tokens.length) return;
    const merged = [...words];
    for (const t of tokens) {
      if (!merged.includes(t)) merged.push(t);
    }
    setWords(merged);
    setNewWord("");
    saveContext(prefix, merged);
  };

  const handleRemoveWord = (target: string) => {
    const next = words.filter((w) => w !== target);
    setWords(next);
    saveContext(prefix, next);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((c) => (c === id ? null : c)), 1400);
    } catch {
      // ignore clipboard error in restricted context
    }
  };

  const formatTime = (iso: string) => {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso.slice(11, 19);
    return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  };

  const openMacSettings = (pane: "mic" | "accessibility" | "input") => {
    if (window.voiceDictateBridge?.openSettings) {
      window.voiceDictateBridge.openSettings(pane);
      return;
    }
    const urlMap = {
      mic: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
      accessibility: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
      input: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
    };
    window.location.href = urlMap[pane];
  };

  const navItems: { id: NavTab; label: string; icon: React.ReactNode; badge?: number }[] = [
    { id: "voice", label: "语音输入", icon: <Mic className="h-4 w-4" /> },
    { id: "hotwords", label: "热词表", icon: <BookText className="h-4 w-4" /> },
    {
      id: "history",
      label: "最近识别",
      icon: <History className="h-4 w-4" />,
      badge: history.length > 0 ? history.length : undefined,
    },
  ];

  const pageTitleMap: Record<NavTab, string> = {
    voice: "语音输入",
    hotwords: "热词表",
    history: "最近识别",
  };

  const handleWindowDrag = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("button, input, select, textarea, a, [role='button'], [data-no-drag]")) {
      return;
    }
    window.voiceDictateBridge?.startDrag?.();
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#16171B] text-foreground">
      {/* 左侧边栏（macOS 原生独立设置窗口风格，顶部区域可拖拽窗口） */}
      <aside className="flex w-[184px] shrink-0 flex-col justify-between border-r border-white/[0.07] bg-[#1B1C21] px-2.5 pb-3 pt-0">
        <div>
          <div className="h-10 w-full" onMouseDown={handleWindowDrag} />
          <div className="space-y-1">
            {navItems.map((item) => {
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setTab(item.id);
                    if (item.id === "history") fetchAll();
                  }}
                  className={cn(
                    "flex w-full items-center justify-between rounded-xl px-3 py-2 text-[12.5px] font-medium transition-colors",
                    active
                      ? "bg-[#0FB876] text-white"
                      : "text-white/75 hover:bg-white/[0.06] hover:text-white"
                  )}
                >
                  <span className="flex items-center gap-2.5">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                  {item.badge !== undefined && (
                    <span
                      className={cn(
                        "rounded-full px-1.5 py-0.5 text-[10px] leading-none",
                        active ? "bg-white/20 text-white" : "bg-white/10 text-muted-foreground"
                      )}
                    >
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* 底部模型状态 */}
        <div className="rounded-xl border border-white/[0.06] bg-black/20 px-3 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-white/85">
            <span
              className={cn(
                "h-1.5 w-1.5 rounded-full",
                status?.status === "ok" ? "bg-emerald-400 animate-pulse" : "bg-amber-400"
              )}
            />
            <span>
              {status?.status === "ok"
                ? `${status.device.toUpperCase()} · ${status.dtype}`
                : loadError
                  ? "服务未连接"
                  : "模型加载中"}
            </span>
          </div>
          <p className="mt-1 truncate text-[10px] text-white/40">Qwen3-ASR-1.7B</p>
        </div>
      </aside>

      {/* 右侧内容主面板 */}
      <main className="flex flex-1 flex-col overflow-hidden">
        {/* 顶栏标题与保存提示（支持原生窗口拖拽） */}
        <header
          onMouseDown={handleWindowDrag}
          className="flex h-12 shrink-0 cursor-default items-center justify-between border-b border-white/[0.06] px-7"
        >
          <h1 className="text-[14px] font-semibold tracking-tight text-white/95">
            {pageTitleMap[tab]}
          </h1>
          <div
            className="flex items-center gap-2.5"
            style={{ WebkitAppRegion: "no-drag" } as React.CSSProperties}
          >
            {savingMsg && <span className="text-[11px] text-emerald-400">{savingMsg}</span>}
          </div>
        </header>

        <div className="flex-1 overflow-y-auto px-7 py-5">
          <div className="mx-auto max-w-[540px] space-y-4">
            {tab === "voice" && (
              <>
                <VoiceWaveHero targetDbfs={config?.target_dbfs ?? -20} />

                {/* 快捷键（每项独立一行，支持自定义快捷键） */}
                <SettingSection
                  title="快捷键"
                  description="点击输入框自定义快捷键，或切换触发方式"
                  flush
                >
                  <SettingList>
                    <SettingRow
                      active={config?.trigger_mode !== "hold"}
                      onClick={() => patchConfig({ trigger_mode: "toggle" })}
                      icon={
                        <span
                          className={cn(
                            "flex h-4 w-4 items-center justify-center rounded-full border",
                            config?.trigger_mode !== "hold"
                              ? "border-[#0FB876] bg-[#0FB876] text-white"
                              : "border-white/25"
                          )}
                        >
                          {config?.trigger_mode !== "hold" && <Check className="h-2.5 w-2.5 stroke-[3]" />}
                        </span>
                      }
                      label="启动语音输入"
                      description="按下可开启语音输入，再按一次结束并上屏"
                      control={
                        <HotkeyRecorder
                          value={config?.toggle_hotkey ?? "fn"}
                          onChange={(next) =>
                            patchConfig({
                              trigger_mode: "toggle",
                              toggle_hotkey: next,
                            })
                          }
                        />
                      }
                    />

                    <SettingRow
                      active={config?.trigger_mode === "hold"}
                      onClick={() => patchConfig({ trigger_mode: "hold" })}
                      icon={
                        <span
                          className={cn(
                            "flex h-4 w-4 items-center justify-center rounded-full border",
                            config?.trigger_mode === "hold"
                              ? "border-[#0FB876] bg-[#0FB876] text-white"
                              : "border-white/25"
                          )}
                        >
                          {config?.trigger_mode === "hold" && <Check className="h-2.5 w-2.5 stroke-[3]" />}
                        </span>
                      }
                      label="按住说话"
                      description="按住可持续语音输入，松手立即识别上屏"
                      control={
                        <HotkeyRecorder
                          value={config?.hold_hotkey ?? ""}
                          onChange={(next) =>
                            patchConfig({
                              trigger_mode: "hold",
                              hold_hotkey: next,
                            })
                          }
                        />
                      }
                    />
                  </SettingList>
                </SettingSection>

                {/* 识别体验（无悬浮胶囊位置选项，默认底部悬浮） */}
                <SettingSection
                  title="识别体验"
                  description="控制实时流式预览与默认语种"
                  flush
                >
                  <SettingList>
                    <SettingRow
                      label="边说边显示（实时自纠正）"
                      description="说话过程中实时显示预览字幕，结合后文自动修正错字"
                      control={
                        <Switch
                          checked={config?.streaming_preview ?? true}
                          onCheckedChange={(v) => patchConfig({ streaming_preview: v })}
                        />
                      }
                    />
                    <SettingRow
                      label="默认识别语言"
                      description="中文模式已原生支持中英夹杂"
                      control={
                        <div className="w-40">
                          <Select
                            value={config ? config.language || "__auto__" : "Chinese"}
                            onValueChange={(v) => patchConfig({ language: v === "__auto__" ? "" : v })}
                          >
                            <SelectTrigger>
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              {LANGUAGE_OPTIONS.map((opt) => (
                                <SelectItem key={opt.value} value={opt.value}>
                                  {opt.label}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        </div>
                      }
                    />
                  </SettingList>
                </SettingSection>

                {/* 系统权限（每项独立一列/行） */}
                <SettingSection
                  title="系统权限"
                  description="每项权限相互独立，缺失时点击右侧直达对应设置页"
                  flush
                >
                  <SettingList>
                    <SettingRow
                      icon={<Mic className="h-4 w-4 text-white/55" />}
                      label="麦克风权限"
                      description="用于录制语音，音频只在本机识别不出网"
                      control={
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => openMacSettings("mic")}
                        >
                          {perms ? (perms.mic ? "已授权 ✓" : "去开启") : "打开设置"}
                        </Button>
                      }
                    />
                    <SettingRow
                      icon={<ShieldCheck className="h-4 w-4 text-white/55" />}
                      label="辅助功能权限"
                      description="用于识别完成后自动 Cmd+V 粘贴到当前光标"
                      control={
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => openMacSettings("accessibility")}
                        >
                          {perms ? (perms.accessibility ? "已授权 ✓" : "去开启") : "打开设置"}
                        </Button>
                      }
                    />
                    <SettingRow
                      icon={<Activity className="h-4 w-4 text-white/55" />}
                      label="输入监控权限"
                      description="用于在其他应用内全局监听语音快捷键"
                      control={
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => openMacSettings("input")}
                        >
                          {perms ? (perms.inputMonitoring ? "已授权 ✓" : "去开启") : "打开设置"}
                        </Button>
                      }
                    />
                  </SettingList>
                </SettingSection>

                {/* 音频与语料（每项独立一行） */}
                <SettingSection
                  title="音频与语料"
                  description="调整小声说话自动增益与本地记录保留策略"
                  flush
                >
                  <SettingList>
                    <SettingRow
                      label="小声说话增益目标"
                      description={`当前目标 ${config?.target_dbfs ?? -20} dBFS，人声门限 ${config?.floor_dbfs ?? -50} dBFS`}
                      control={
                        <div className="inline-flex rounded-lg border border-white/[0.08] bg-black/25 p-0.5">
                          {[
                            { label: "标准 (-20)", target: -20, floor: -50 },
                            { label: "超轻声 (-16)", target: -16, floor: -56 },
                          ].map((preset) => (
                            <button
                              key={preset.label}
                              type="button"
                              onClick={() =>
                                patchConfig({ target_dbfs: preset.target, floor_dbfs: preset.floor })
                              }
                              className={cn(
                                "rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors",
                                (config?.target_dbfs ?? -20) === preset.target
                                  ? "bg-white/[0.12] text-white"
                                  : "text-white/50 hover:text-white/80"
                              )}
                            >
                              {preset.label}
                            </button>
                          ))}
                        </div>
                      }
                    />
                    <SettingRow
                      label="本地留存识别记录"
                      description="保存本地音频与转写文本到 corpus 目录（即左侧「最近识别」数据源）"
                      control={
                        <Switch
                          checked={config?.save_corpus ?? true}
                          onCheckedChange={(v) => patchConfig({ save_corpus: v })}
                        />
                      }
                    />
                  </SettingList>
                </SettingSection>
              </>
            )}

            {tab === "hotwords" && (
              <SettingSection
                title="上下文热词表（context.txt）"
                description="修改后立即热重载生效，无需重启模型服务"
                action={contextMsg ? <Badge variant="default">{contextMsg}</Badge> : undefined}
              >
                <div className="space-y-4">
                  <div className="space-y-1.5">
                    <label className="text-[11px] font-medium text-white/60">场景提示语</label>
                    <div className="flex gap-2">
                      <Input
                        value={prefix}
                        onChange={(e) => setPrefix(e.target.value)}
                        placeholder="例如：程序员技术对话，常见词"
                      />
                      <Button variant="secondary" onClick={() => saveContext(prefix, words)}>
                        保存场景
                      </Button>
                    </div>
                  </div>

                  <div className="h-px w-full bg-white/[0.06]" />

                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <label className="text-[11px] font-medium text-white/60">
                        常用专有名词（{words.length} 个）
                      </label>
                      <span className="text-[11px] text-white/40">建议控制在 10–30 个常用词以内</span>
                    </div>

                    <div className="flex flex-wrap gap-1.5 rounded-xl border border-white/[0.06] bg-black/20 p-3">
                      {words.length === 0 ? (
                        <span className="text-xs text-white/35">暂无热词，在下方添加</span>
                      ) : (
                        words.map((w) => (
                          <Badge key={w} variant="secondary" className="gap-1 py-1 pl-2.5 pr-1.5">
                            <span>{w}</span>
                            <button
                              type="button"
                              onClick={() => handleRemoveWord(w)}
                              className="rounded-full p-0.5 text-white/45 hover:bg-white/10 hover:text-white"
                              aria-label={`删除 ${w}`}
                            >
                              <X className="h-3 w-3" />
                            </button>
                          </Badge>
                        ))
                      )}
                    </div>

                    <div className="flex gap-2">
                      <Input
                        value={newWord}
                        onChange={(e) => setNewWord(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            handleAddWord();
                          }
                        }}
                        placeholder="输入热词后回车添加（支持逗号批量粘贴）"
                      />
                      <Button onClick={handleAddWord} className="gap-1">
                        <Plus className="h-3.5 w-3.5" />
                        添加
                      </Button>
                    </div>
                  </div>
                </div>
              </SettingSection>
            )}

            {tab === "history" && (
              <SettingSection
                title="最近识别记录"
                description="读取原项目自带的本地语料留存（corpus），可在「语音输入 → 音频与语料」中随时关闭"
              >
                {history.length === 0 ? (
                  <div className="flex flex-col items-center justify-center gap-2 py-10 text-center">
                    <AudioWaveform className="h-7 w-7 text-white/25" />
                    <p className="text-xs text-white/50">暂无本地识别记录</p>
                    <p className="text-[11px] text-white/35">
                      按 Fn 说一句话后，这里会显示每条转写详情与耗时
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {history.map((item) => (
                      <div
                        key={item.id}
                        className="group rounded-xl border border-white/[0.06] bg-black/20 p-3 transition-colors hover:bg-white/[0.04]"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <p className="text-xs leading-relaxed text-white/90">{item.text}</p>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="h-6 w-6 shrink-0 opacity-60 group-hover:opacity-100"
                            onClick={() => handleCopy(item.id, item.text)}
                            title="复制文本"
                          >
                            {copiedId === item.id ? (
                              <Check className="h-3.5 w-3.5 text-emerald-400" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </Button>
                        </div>
                        <div className="mt-2 flex flex-wrap items-center gap-2 text-[10px] text-white/45">
                          <span>{formatTime(item.timestamp)}</span>
                          <span>·</span>
                          <span>{item.duration_s.toFixed(1)}s 音频</span>
                          {item.latency_ms?.total_ms != null && (
                            <>
                              <span>·</span>
                              <span className="inline-flex items-center gap-1 text-emerald-400/85">
                                <Activity className="h-2.5 w-2.5" />
                                {Math.round(item.latency_ms.total_ms)} ms
                              </span>
                            </>
                          )}
                          {item.gain_db != null && item.gain_db > 3 && (
                            <Badge variant="outline" className="h-4 px-1.5 text-[9px]">
                              轻声增益 +{item.gain_db.toFixed(1)} dB
                            </Badge>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </SettingSection>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
