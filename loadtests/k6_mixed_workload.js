import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://127.0.0.1:8000";

const localShare = new Rate("llm_router_local_tier_share");
const escalationShare = new Rate("llm_router_escalation_share");
const headerContract = new Rate("llm_router_header_contract");
const chatLatency = new Trend("llm_router_chat_latency_ms", true);

const PROMPTS = [
  {
    name: "en-easy-sanitizer",
    content:
      "Polish this short paragraph and fix grammar: The team are going to the office tomorrow.",
  },
  {
    name: "en-hard-sanitizer",
    content:
      "Rewrite this dense academic paragraph for a journal, preserving citations, hedging, technical terms, and the author's argument structure. Flag every claim that lacks a source.",
  },
  {
    name: "bg-easy-sanitizer",
    content:
      "Редактирай този кратък абзац и поправи граматиката: Екипа отиват в офиса утре.",
  },
  {
    name: "bg-hard-rag",
    content:
      "Сравни две противоречащи си правни становища за правото на жалба, цитирай конкретни членове и отбележи къде практиката е неясна. Не измисляй източници.",
  },
  {
    name: "en-easy-rag",
    content: "What documents do I need to renew a residence permit? Answer in two sentences.",
  },
  {
    name: "en-hard-rag",
    content:
      "Analyze conflicting statutory interpretations of appeal deadlines across two jurisdictions, quote the controlling articles, and state which reading a first-instance clerk should apply.",
  },
];

export const options = {
  scenarios: {
    mixed_chat: {
      executor: "ramping-vus",
      startVUs: 0,
      stages: [
        { duration: "20s", target: 5 },
        { duration: "40s", target: 10 },
        { duration: "20s", target: 0 },
      ],
      gracefulRampDown: "10s",
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.05"],
    http_req_duration: ["p(95)<5000"],
    llm_router_chat_latency_ms: ["p(95)<5000"],
    llm_router_header_contract: ["rate>0.99"],
    llm_router_local_tier_share: ["rate>=0"],
    llm_router_escalation_share: ["rate>=0"],
  },
};

export default function mixedWorkload() {
  const prompt = PROMPTS[Math.floor(Math.random() * PROMPTS.length)];
  const stream = Math.random() < 0.35;
  const payload = JSON.stringify({
    model: "local-llama",
    messages: [{ role: "user", content: prompt.content }],
    temperature: 0,
    stream: stream,
  });
  const response = http.post(`${BASE_URL}/v1/chat/completions`, payload, {
    headers: { "Content-Type": "application/json" },
    timeout: "30s",
    tags: { prompt: prompt.name, stream: stream ? "true" : "false" },
  });

  const tier = response.headers["X-Router-Tier"] || response.headers["x-router-tier"];
  const variant =
    response.headers["X-Router-Variant"] || response.headers["x-router-variant"];
  const headersOk = Boolean(tier) && Boolean(variant) && (tier === "local" || tier === "frontier");

  headerContract.add(headersOk);
  localShare.add(tier === "local");
  escalationShare.add(tier === "frontier");
  chatLatency.add(response.timings.duration);

  check(response, {
    "status is 200": (res) => res.status === 200,
    "X-Router-Tier is local or frontier": () => tier === "local" || tier === "frontier",
    "X-Router-Variant is present": () => Boolean(variant),
    "stream responses end with [DONE]": (res) =>
      !stream || String(res.body).indexOf("data: [DONE]") !== -1,
  });

  sleep(0.2);
}
