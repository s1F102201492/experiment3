import GuideScreen from "@/app/_components/GuideScreen";

export const metadata = {
  title: "横断歩道ナビ（Gemini）",
};

export default function GeminiGuidePage() {
  return <GuideScreen provider="gemini" providerLabel="Gemini" />;
}
