import * as React from "react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";

interface SettingSectionProps {
  title: string;
  description?: string;
  action?: React.ReactNode;
  flush?: boolean;
  className?: string;
  children: React.ReactNode;
}

/**
 * 统一分节卡片容器：所有卡片的标题与副标题间距（space-y-1.5）、内边距与边框由本组件唯一定义，
 * 不使用 overflow-hidden，避免内部弹出层被裁剪。
 */
export function SettingSection({
  title,
  description,
  action,
  flush = false,
  className,
  children,
}: SettingSectionProps) {
  return (
    <section
      className={cn(
        "rounded-2xl border border-white/[0.08] bg-[#1E2026] shadow-[0_1px_0_rgba(255,255,255,0.03)_inset]",
        className
      )}
    >
      <header className="flex items-start justify-between gap-4 rounded-t-2xl border-b border-white/[0.06] px-5 py-4">
        <div className="space-y-1.5">
          <h2 className="text-[13px] font-medium leading-none tracking-tight text-white/90">
            {title}
          </h2>
          {description && (
            <p className="text-[11.5px] leading-snug text-muted-foreground">{description}</p>
          )}
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </header>
      <div className={cn("rounded-b-2xl", flush ? "" : "px-5 py-4")}>{children}</div>
    </section>
  );
}

export function SettingList({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return <div className={cn("divide-y divide-white/[0.06]", className)}>{children}</div>;
}

interface SettingRowProps {
  label: string;
  description?: string;
  icon?: React.ReactNode;
  control: React.ReactNode;
  active?: boolean;
  onClick?: () => void;
  className?: string;
}

/**
 * 统一单行设置条目：每一项权限或设置独立占一行，左侧文字说明、右侧控件对齐。
 */
export function SettingRow({
  label,
  description,
  icon,
  control,
  active,
  onClick,
  className,
}: SettingRowProps) {
  return (
    <div
      onClick={onClick}
      className={cn(
        "flex min-h-[56px] items-center justify-between gap-4 px-5 py-3 transition-colors first:rounded-t-none last:rounded-b-2xl",
        onClick && "cursor-pointer hover:bg-white/[0.025]",
        active && "bg-emerald-500/[0.05]",
        className
      )}
    >
      <div className="flex min-w-0 items-center gap-3">
        {icon && <div className="shrink-0">{icon}</div>}
        <div className="min-w-0 space-y-1">
          <div className="text-[12.5px] font-medium leading-none text-white/90">{label}</div>
          {description && (
            <div className="text-[11px] leading-snug text-muted-foreground">{description}</div>
          )}
        </div>
      </div>
      <div className="shrink-0" onClick={(e) => e.stopPropagation()}>
        {control}
      </div>
    </div>
  );
}

interface HotkeyRecorderProps {
  value: string;
  onChange: (next: string) => void;
  placeholder?: string;
}

const PRESET_KEYS = [
  { label: "fn", value: "fn" },
  { label: "右 Option ⌥", value: "right_option" },
  { label: "右 Command ⌘", value: "right_command" },
];

function formatKeyEvent(e: KeyboardEvent): string | null {
  if (e.key === "Escape") return null;
  if (e.code === "AltRight") return "right_option";
  if (e.code === "MetaRight") return "right_command";
  if (e.code === "ControlRight") return "right_control";
  if (e.code === "ShiftRight") return "right_shift";
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(e.key)) return null;

  const mods: string[] = [];
  if (e.ctrlKey) mods.push("⌃");
  if (e.altKey) mods.push("⌥");
  if (e.shiftKey) mods.push("⇧");
  if (e.metaKey) mods.push("⌘");

  let main = e.key.length === 1 ? e.key.toUpperCase() : e.key;
  if (e.code === "Space") main = "Space";
  return [...mods, main].join(" ");
}

function displayHotkey(value: string): string {
  if (value === "right_option") return "右 ⌥";
  if (value === "right_command") return "右 ⌘";
  if (value === "right_control") return "右 ⌃";
  if (value === "right_shift") return "右 ⇧";
  return value;
}

/**
 * 微信输入法风格的快捷键录制框：Portal 渲染固定定位浮层，自动避让视口底部，不被任何卡片容器裁剪。
 */
export function HotkeyRecorder({
  value,
  onChange,
  placeholder = "设置快捷键",
}: HotkeyRecorderProps) {
  const [recording, setRecording] = useState(false);
  const [coords, setCoords] = useState<{ top: number; right: number; flipUp: boolean } | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);

  const updatePosition = () => {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const flipUp = window.innerHeight - rect.bottom < 105;
    setCoords({
      top: flipUp ? rect.top - 6 : rect.bottom + 6,
      right: Math.max(8, window.innerWidth - rect.right),
      flipUp,
    });
  };

  useLayoutEffect(() => {
    if (!recording) {
      setCoords(null);
      return;
    }
    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [recording]);

  useEffect(() => {
    if (!recording) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Escape") {
        setRecording(false);
        return;
      }
      const formatted = formatKeyEvent(e);
      if (formatted) {
        onChange(formatted);
        setRecording(false);
      }
    };
    const handleOutside = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        boxRef.current &&
        !boxRef.current.contains(target) &&
        (!popoverRef.current || !popoverRef.current.contains(target))
      ) {
        setRecording(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown, true);
    window.addEventListener("mousedown", handleOutside);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      window.removeEventListener("mousedown", handleOutside);
    };
  }, [recording, onChange]);

  return (
    <div ref={boxRef} className="relative">
      <div
        onClick={() => setRecording(true)}
        role="button"
        tabIndex={0}
        className={cn(
          "flex h-7 min-w-[118px] cursor-pointer items-center justify-between gap-2 rounded-lg border px-2.5 text-xs transition-all",
          recording
            ? "border-emerald-500/70 bg-emerald-500/10 text-emerald-300 ring-2 ring-emerald-500/20"
            : value
              ? "border-white/[0.12] bg-white/[0.06] text-white/90 hover:border-white/20"
              : "border-white/[0.08] bg-white/[0.03] text-white/40 hover:border-white/15"
        )}
      >
        <span className="truncate font-mono text-[11px]">
          {recording ? "按下快捷键…" : value ? displayHotkey(value) : placeholder}
        </span>
        {value && !recording && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onChange("");
            }}
            className="flex h-4 w-4 items-center justify-center rounded-full bg-white/10 text-white/60 hover:bg-white/20 hover:text-white"
            aria-label="清除快捷键"
          >
            <X className="h-2.5 w-2.5" />
          </button>
        )}
      </div>

      {recording &&
        coords &&
        createPortal(
          <div
            ref={popoverRef}
            style={{
              position: "fixed",
              top: coords.top,
              right: coords.right,
              transform: coords.flipUp ? "translateY(-100%)" : undefined,
            }}
            className="z-[9999] w-56 rounded-xl border border-white/[0.12] bg-[#25272E] p-2.5 shadow-2xl"
          >
            <p className="mb-1.5 px-1 text-[10.5px] text-white/55">
              直接按组合键，或点选单键：
            </p>
            <div className="flex flex-wrap gap-1">
              {PRESET_KEYS.map((preset) => (
                <button
                  key={preset.value}
                  type="button"
                  onClick={() => {
                    onChange(preset.value);
                    setRecording(false);
                  }}
                  className="rounded-md border border-white/[0.08] bg-white/[0.06] px-2 py-1 text-[10.5px] font-medium text-white/85 hover:bg-emerald-500/20 hover:text-emerald-300"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
