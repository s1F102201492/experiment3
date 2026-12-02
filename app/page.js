import Link from "next/link";

const choices = [
  {
    href: "/gpt",
    label: "GPT",
    position: "上半分",
    className: "bg-yellow-400 text-black",
  },
  {
    href: "/gemini",
    label: "Gemini",
    position: "下半分",
    className: "bg-sky-300 text-black",
  },
];

export default function Home() {
  return (
    <main className="fixed inset-0 grid grid-rows-2 bg-black">
      <h1 className="sr-only">
        案内に使うAIを選んでください。画面の上半分がGPT、下半分がGeminiです。
      </h1>
      {choices.map((choice) => (
        <Link
          key={choice.href}
          href={choice.href}
          aria-label={`${choice.label}で案内する。画面の${choice.position}`}
          className={`flex touch-manipulation select-none flex-col items-center justify-center gap-4 border-8 border-white px-4 font-bold focus:outline-none focus-visible:border-blue-700 ${choice.className}`}
        >
          <span className="text-7xl leading-tight sm:text-9xl">
            {choice.label}
          </span>
          <span className="text-2xl sm:text-4xl">押すと{choice.label}で案内します</span>
        </Link>
      ))}
    </main>
  );
}
