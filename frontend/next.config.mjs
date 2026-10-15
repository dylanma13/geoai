// Forward only GeoAI endpoints to the loopback API. Allow for a cold model load.
export default {
  devIndicators: false,
  agentRules: false,
  experimental: { agentUpgrade: false, proxyTimeout: 180000 },
  async rewrites() {
    return ["health", "predict"].map(route => ({
      source: "/api/" + route, destination: "http://127.0.0.1:8000/" + route
    }));
  },
};
