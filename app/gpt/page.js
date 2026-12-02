import GuideScreen from "@/app/_components/GuideScreen";

export const metadata = {
  title: "横断歩道ナビ（GPT）",
};

export default function GptGuidePage() {
  return <GuideScreen provider="openai" providerLabel="GPT" />;
}
