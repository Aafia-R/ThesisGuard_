// Simple, consistent line icons (24px grid, 1.75px stroke, currentColor). Decorative only:
// every icon sits next to visible text, so it is hidden from screen readers.

const PATHS: Record<string, string> = {
  shield: "M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z M9 12l2 2 4-4",
  home: "M4 11l8-7 8 7 M6 9.5V20h12V9.5",
  back: "M19 12H5 M11 6l-6 6 6 6",
  hangup: "M3 14.5c5-4.7 13-4.7 18 0l-2.4 2.8-3.6-1.2v-2.6a10 10 0 0 0-6 0v2.6l-3.6 1.2z",
  chat: "M4 5h16v11H10l-5 4v-4H4z",
  file: "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5z M14 3v5h5 M9 13h6 M9 17h6",
  overview: "M4 5h7v6H4z M13 5h7v4h-7z M13 11h7v8h-7z M4 13h7v6H4z",
  book: "M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2V5z M4 19a2 2 0 0 1 2-2h13",
  users: "M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6 M16 4.5a3.5 3.5 0 0 1 0 6.5 M21 20c0-2.8-1.7-5-4-5.7",
  mic: "M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z M5 11a7 7 0 0 0 14 0 M12 18v3",
  keyboard: "M3 7h18v10H3z M7 10h.01 M11 10h.01 M15 10h.01 M7 14h10",
  play: "M8 5v14l11-7z",
  stop: "M7 7h10v10H7z",
  replay: "M4 12a8 8 0 1 0 2.3-5.6 M4 4v4h4",
  check: "M5 12l4 4 10-10",
  logout: "M15 4h4v16h-4 M10 8l-4 4 4 4 M6 12h10",
  speaker: "M4 9h4l5-4v14l-5-4H4z M16 9a4 4 0 0 1 0 6",
  "speaker-off": "M4 9h4l5-4v14l-5-4H4z M16 9l5 6 M21 9l-5 6",
};

export function Icon({ name, size = 18 }: { name: keyof typeof PATHS | string; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d={PATHS[name] ?? ""} />
    </svg>
  );
}
