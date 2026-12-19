// The examination panel. Keys are the backend's examiner identifiers
// (backend/modules/viva_questions/categories.py). The professors are FICTIONAL
// characters with original, static illustrations in src/assets/professors/
// (replace the three SVG files, same file names, to use other artwork).
// Each professor is read with a different on-device voice where the device has
// several (useBrowserSpeech.ts); pitch stays natural and the rate slightly slow, for clarity.

import methodologist from "../assets/professors/research-methodologist.svg";
import critic from "../assets/professors/research-critic.svg";
import technical from "../assets/professors/technical-examiner.svg";

export interface Professor {
  key: string;
  name: string;
  title: string;
  focus: string;
  portrait: string;
  voice: { rate: number };
}

export const PROFESSORS: Professor[] = [
  {
    key: "research_methodologist",
    name: "Prof. Eleanor Hart",
    title: "Research Methodologist",
    focus: "Design, sampling, validity and methods",
    portrait: methodologist,
    voice: { rate: 0.95 },
  },
  {
    key: "research_critic",
    name: "Prof. Daniel Okafor",
    title: "Research Critic",
    focus: "Research gap, novelty and alternative explanations",
    portrait: critic,
    voice: { rate: 0.95 },
  },
  {
    key: "technical_examiner",
    name: "Prof. Mei Lin Chen",
    title: "Technical Examiner",
    focus: "Technical decisions, implementation and results",
    portrait: technical,
    voice: { rate: 0.95 },
  },
];

export function professorOf(key: string | null | undefined): Professor | undefined {
  return PROFESSORS.find((professor) => professor.key === key);
}
