#!/usr/bin/env python3
"""
Script de test des outils MCP utilisés dans fars_local_v2.py.

Transport : MCP Streamable HTTP (spec 2024-11-05)
  1. POST initialize  → récupère Mcp-Session-Id dans le header de réponse
  2. POST tools/list  → liste les outils disponibles (avec Mcp-Session-Id)
  3. POST tools/call  → appel de chaque outil (avec Mcp-Session-Id)
  Les réponses arrivent en SSE (text/event-stream), on parse la ligne "data: ..."

Run : python3 test_mcp_tools.py
"""

import asyncio
import json
import httpx
from typing import Any

# ============================================================================
# Paramètres du test (issus du log fourni)
# ============================================================================

DATE = "2023-06-27"
DEPARTEMENT = 6
HORIZON = 0
TARGETS = ["nbsinister", "ressource", "timeintervention"]
SCALE = "3"
GRAPH_CONSTRUCT = "risk-size-zonemeteo-degree-a3-r5-t0.3"
ZONES = [61, 62, 63, 64, 65, 66, 67]

loss = "flwki-id{departement}"

PREDICTION_PATHS = {
    "nbsinister": f"/home/caron/Bureau/FirePredictionInference/interface/hexagones/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_nbsinister-kmeans-5-Class-Dept_classification_{loss}/hexagone_2023_06_27_nbsinister.csv",
    "ressource": f"/home/caron/Bureau/FirePredictionInference/interface/hexagones/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_ressource-kmeans-5-Class-Dept_classification_{loss}/hexagone_2023_06_27_ressource.csv",
    "timeintervention": f"/home/caron/Bureau/FirePredictionInference/interface/hexagones/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_timeintervention-kmeans-5-Class-Dept_classification_{loss}/hexagone_2023_06_27_timeintervention.csv",
}

MODEL_PATHS = {
    "nbsinister": f"/home/caron/Bureau/FirePredictionInference/zone_meteo_model/models/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_nbsinister-kmeans-5-Class-Dept_classification_{loss}/GRU_search_full_10_0_all_one_nbsinister-kmeans-5-Class-Dept_classification_{loss}.pkl",
    "ressource": f"/home/caron/Bureau/FirePredictionInference/zone_meteo_model/models/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_ressource-kmeans-5-Class-Dept_classification_{loss}/GRU_search_full_10_0_all_one_ressource-kmeans-5-Class-Dept_classification_{loss}.pkl",
    "timeintervention": f"/home/caron/Bureau/FirePredictionInference/zone_meteo_model/models/occurence_01_06_25/full_all_3_0_risk-size-zonemeteo-degree-a3-r5-t0.3_node/GRU_search_full_10_0_all_one_timeintervention-kmeans-5-Class-Dept_classification_{loss}/GRU_search_full_10_0_all_one_timeintervention-kmeans-5-Class-Dept_classification_{loss}.pkl",
}

SHAP_PATHS: dict = {}

MCP_BASE_URL = "https://cynthia-unturbaned-overconfidently.ngrok-free.dev"

# ============================================================================
# Client MCP – Streamable HTTP
# ============================================================================

_HEADERS_BASE = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

_req_counter = 0


def _next_id() -> int:
    global _req_counter
    _req_counter += 1
    return _req_counter


def _parse_sse(text: str) -> Any:
    """Extrait le premier objet JSON d'une réponse SSE (data: {...})."""
    for line in text.splitlines():
        if line.startswith("data: "):
            try:
                return json.loads(line[6:])
            except json.JSONDecodeError:
                pass
    return None


class MCPSession:
    """Session MCP Streamable HTTP. Réutilise le même Mcp-Session-Id."""

    def __init__(self, client: httpx.AsyncClient, server_url: str):
        self.client = client
        self.url = server_url
        self.session_id: str | None = None

    async def initialize(self) -> list[str]:
        """Initialise la session et renvoie la liste des noms d'outils."""
        payload = {
            "jsonrpc": "2.0",
            "id": _next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test-mcp-tools", "version": "1.0"},
            },
        }
        r = await self.client.post(
            self.url, json=payload, headers=_HEADERS_BASE, timeout=20.0
        )
        r.raise_for_status()
        self.session_id = r.headers.get("mcp-session-id")

        # Liste les outils directement
        return await self.list_tools()

    async def list_tools(self) -> list[str]:
        """Renvoie la liste des noms d'outils disponibles."""
        body = await self._post({"jsonrpc": "2.0", "id": _next_id(), "method": "tools/list", "params": {}})
        tools = body.get("result", {}).get("tools", []) if body else []
        return [t["name"] for t in tools]

    async def call_tool(self, tool_name: str, arguments: dict, timeout: float = 180.0) -> dict:
        """Appelle un outil et renvoie {'success', 'result'|'error'}."""
        payload = {
            "jsonrpc": "2.0",
            "id": _next_id(),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        try:
            body = await self._post(payload, timeout=timeout)
            if body is None:
                return {"success": False, "error": "Réponse vide ou non parseable"}
            if "error" in body:
                return {"success": False, "error": body["error"]}
            return {"success": True, "result": body.get("result")}
        except httpx.HTTPStatusError as exc:
            return {"success": False, "error": f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    async def _post(self, payload: dict, timeout: float = 30.0) -> Any:
        headers = {**_HEADERS_BASE}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        r = await self.client.post(self.url, json=payload, headers=headers, timeout=timeout)
        r.raise_for_status()
        ct = r.headers.get("content-type", "")
        if "text/event-stream" in ct:
            return _parse_sse(r.text)
        return r.json()


# ============================================================================
# Affichage
# ============================================================================

def _preview(result: Any, n: int = 400) -> str:
    content = result.get("content") if isinstance(result, dict) else result
    if isinstance(content, list) and content:
        first = content[0]
        return str(first.get("text", first) if isinstance(first, dict) else first)[:n]
    return str(result)[:n]


def show(label: str, res: dict) -> None:
    if res["success"]:
        print(f"  ✅  {label}")
        print(f"      {_preview(res['result'])}")
    else:
        print(f"  ❌  {label}")
        print(f"      {str(res['error'])[:250]}")


async def run_tool(session: MCPSession, tool: str, args: dict, label: str, all_results: dict) -> None:
    res = await session.call_tool(tool, args)
    show(label, res)
    all_results[label] = res


# ============================================================================
# Groupes de tests
# ============================================================================

async def test_wildfire(client: httpx.AsyncClient, all_results: dict) -> None:
    url = f"{MCP_BASE_URL}/wildfire/mcp"
    print("\n── Wildfire MCP ─────────────────────────────────────────────")
    session = MCPSession(client, url)
    tools = await session.initialize()
    print(f"  Outils ({len(tools)}) : {tools}")

    await run_tool(session, "get_target_description",
        {"target": "nbsinister"},
        "get_target_description(nbsinister)", all_results)

    await run_tool(session, "get_scores",
        {"target": "nbsinister", "departement": DEPARTEMENT, "horizon": HORIZON,
         "model_paths": MODEL_PATHS, "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        "get_scores(nbsinister)", all_results)

    await run_tool(session, "get_shap_values",
        {"num_zone": "global", "departement": DEPARTEMENT, "target": "nbsinister",
         "horizon": HORIZON,
         "shap_path": SHAP_PATHS.get("nbsinister", ""),
         "model_paths": MODEL_PATHS, "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        "get_shap_values(nbsinister, global)", all_results)

    await run_tool(session, "get_one_sample_probabilities_prediction",
        {"csv_path": PREDICTION_PATHS["nbsinister"],
         "target": "nbsinister",
         "horizon": HORIZON,
         "departement": DEPARTEMENT,
         "num_zone": ZONES[0],
         "date": DATE,
         "model_paths": MODEL_PATHS,
         "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        f"get_one_sample_probabilities_prediction(zone={ZONES[0]})", all_results)

    await run_tool(session, "plot_normalized_histogram",
        {"target": "nbsinister", "departement": DEPARTEMENT,
         "model_paths": MODEL_PATHS, "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        "plot_normalized_histogram(nbsinister)", all_results)

    await run_tool(session, "get_time_series_for_all_regions",
        {"target": "nbsinister", "horizon": HORIZON, "departement": DEPARTEMENT,
         "model_paths": MODEL_PATHS, "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        "get_time_series_for_all_regions(nbsinister)", all_results)

    await run_tool(session, "get_correlation_targets",
        {"departement": DEPARTEMENT, "model_paths": MODEL_PATHS,
         "targets": TARGETS,
         "scale": SCALE, "graph_construct": GRAPH_CONSTRUCT},
        "get_correlation_targets", all_results)

    # calculate_correlation attend des tableaux bruts (ypred, yvalues) — outil utilitaire bas niveau,
    # pas utilisé directement dans le workflow FARS (get_correlation_targets le remplace).


async def test_bulletin(client: httpx.AsyncClient, all_results: dict) -> None:
    url = f"{MCP_BASE_URL}/bulletin-meteo/mcp"
    print("\n── Bulletin Météo MCP ───────────────────────────────────────")
    session = MCPSession(client, url)
    tools = await session.initialize()
    print(f"  Outils ({len(tools)}) : {tools}")

    # Le paramètre s'appelle "date_vigi" (pas "date") d'après le schéma du serveur
    await run_tool(session, "telecharger_bulletin_vigilance",
        {"date_vigi": DATE},
        "telecharger_bulletin_vigilance", all_results)


async def test_uncertainty(client: httpx.AsyncClient, all_results: dict) -> None:
    url = f"{MCP_BASE_URL}/uncertainty/mcp"
    print("\n── Uncertainty MCP ──────────────────────────────────────────")
    session = MCPSession(client, url)
    tools = await session.initialize()
    print(f"  Outils ({len(tools)}) : {tools}")

    await run_tool(session, "compute_metrics_single_model",
        {
            "text": (
                f"Date: {DATE}, Département: {DEPARTEMENT}, Target: nbsinister, "
                f"Zone: {ZONES[0]}, Prédiction: Classe 2. "
                f"Signaux: température élevée (+0.42), humidité faible (-0.30), "
                f"sécheresse importante, risque feux élevé selon le modèle."
            ),
            "labels": ["Nul", "Faible", "Moyen", "Élevé", "Extrême"],
        },
        "compute_metrics_single_model", all_results)


async def test_plotly(client: httpx.AsyncClient, all_results: dict) -> None:
    url = f"{MCP_BASE_URL}/plotly/mcp"
    print("\n── Plotly MCP ───────────────────────────────────────────────")
    session = MCPSession(client, url)
    tools = await session.initialize()
    print(f"  Outils ({len(tools)}) : {tools}")

    # "colors" attend une string (couleur unique), pas une liste
    await run_tool(session, "create_bar_chart",
        {"x_data": ["C0","C1","C2","C3","C4"],
         "y_data": [0.20, 0.30, 0.25, 0.15, 0.10],
         "colors": "#636EFA",
         "name": "Distribution nbsinister – zone 61"},
        "create_bar_chart", all_results)

    await run_tool(session, "create_scatter_plot",
        {"x_data": list(range(1, 8)),
         "y_data": [1.2, 2.5, 1.8, 3.0, 2.1, 2.8, 1.5],
         "name": "Scatter test – zones 61–67"},
        "create_scatter_plot", all_results)

    await run_tool(session, "create_line_chart",
        {"x_data": ["2023-01","2023-02","2023-03","2023-04","2023-05","2023-06"],
         "y_data": [0.8, 1.2, 1.5, 2.1, 2.8, 3.2],
         "name": "Série nbsinister – zone 61",
         "color": "#636EFA", "dash": "solid"},
        "create_line_chart", all_results)

    await run_tool(session, "create_heatmap_chart",
        {"x_data": ["C0","C1","C2","C3","C4"],
         "y_data": [str(z) for z in ZONES],
         "z_data": [
             [0.40, 0.30, 0.15, 0.10, 0.05],
             [0.35, 0.35, 0.18, 0.08, 0.04],
             [0.25, 0.30, 0.25, 0.15, 0.05],
             [0.30, 0.28, 0.22, 0.12, 0.08],
             [0.20, 0.25, 0.28, 0.18, 0.09],
             [0.15, 0.22, 0.30, 0.22, 0.11],
             [0.10, 0.20, 0.28, 0.25, 0.17],
         ],
         "name": "Heatmap nbsinister par zone"},
        "create_heatmap_chart", all_results)


# ============================================================================
# Main
# ============================================================================

async def main() -> None:
    print("=" * 65)
    print("TEST DES OUTILS MCP – FARS  (Streamable HTTP, Mcp-Session-Id)")
    print(f"  Date       : {DATE}")
    print(f"  Département: {DEPARTEMENT}")
    print(f"  Targets    : {TARGETS}")
    print(f"  Scale      : {SCALE}  |  graph_construct: {GRAPH_CONSTRUCT}")
    print("=" * 65)

    all_results: dict = {}

    async with httpx.AsyncClient() as client:
        for label, fn in [
            ("Wildfire",       test_wildfire),
            ("Bulletin Météo", test_bulletin),
            ("Uncertainty",    test_uncertainty),
            ("Plotly",         test_plotly),
        ]:
            try:
                await fn(client, all_results)
            except Exception as exc:
                print(f"\n  ⚠️  Erreur connexion {label}: {exc}")

    passed = [k for k, v in all_results.items() if v.get("success")]
    failed = [k for k, v in all_results.items() if not v.get("success")]

    print("\n" + "=" * 65)
    print("RÉSUMÉ")
    print(f"  Total  : {len(all_results)}")
    print(f"  ✅ OK  : {len(passed)}")
    print(f"  ❌ KO  : {len(failed)}")
    if failed:
        print("\n  Outils en échec :")
        for name in failed:
            err = all_results[name].get("error", "?")
            print(f"    - {name}: {str(err)[:120]}")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
