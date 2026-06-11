import json
import os
import logging
import asyncio
from typing import Any, List, Optional
from pathlib import Path
from jinja2 import Template

from agents.agent import Agent
from agents.run import Runner, RunConfig
from agents.model_settings import ModelSettings
from agents.items import TResponseInputItem
from agents.run_context import RunContextWrapper
from agents.tracing.create import trace
from agents.tool import HostedMCPTool, FileSearchTool
from agents.mcp import MCPServerStdio
from agents.agent_output import AgentOutputSchema

from pydantic import BaseModel

import sys

import geopandas as gpd

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory of the current directory
parent_dir = os.path.dirname(current_dir)

# Insert the parent directory into sys.path
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from mymcps.fire_mcp import get_zones_for_departement, get_monotone_plot
from fars_helper import run_fars_agent_for_all_zones
from report_agent import report_agent

import sys
from pathlib import Path
# Add tools directory to path to import geo_to_svg

from geo_to_svg import gdf_to_svg_paths

USE_LOG = True
USE_SAMPLE_LOG = True
USE_FARS_LOG = True
SKIP_REPORT = True  # Désactive l'agent Report sans supprimer le code
# LOG_DIR will be set dynamically from workflow_input

def _make_log_key(**kwargs):
  normalized = {}
  for key, value in kwargs.items():
    if key == "departement" and value is not None:
      try:
        normalized[key] = str(int(value))
      except ValueError:
        normalized[key] = str(value)
    elif key == "horizon" and value is not None:
      try:
        # Keep one decimal place for floats to match JSON keys like '0.0'
        normalized[key] = f"{float(value):.1f}"
      except ValueError:
        normalized[key] = str(value)
    else:
      normalized[key] = str(value)
  return "|".join(f"{key}={val}" for key, val in sorted(normalized.items()))

def _get_agent_log(agent_name: str, key: str, log_dir: Path, target: str = None):
  if target:
    log_path = log_dir / f"{agent_name}_{target}.json"
  else:
    log_path = log_dir / f"{agent_name}.json"
    
  if not log_path.exists():
    if target:
      log_path = log_dir / '..' / 'run_0' / f"{agent_name}_{target}.json"
    else:
      log_path = log_dir / '..' / 'run_0' / f"{agent_name}.json"
      
    if not log_path.exists():
      return None
  try:
    logs = json.loads(log_path.read_text())
  except json.JSONDecodeError:
    return None
  return logs.get(key)

def _save_agent_log(agent_name: str, key: str, content: dict, log_dir: Path, target: str = None):
  log_dir.mkdir(parents=True, exist_ok=True)
  
  # Pour le log 'fars', on inclut la date dans le nom du fichier
  if agent_name == "fars":
    # La clé est du style "date=2023-06-15|departement=6|horizon=all"
    date_val = None
    for part in key.split("|"):
      if part.startswith("date="):
        date_val = part.split("=", 1)[1]
        break
    if date_val:
      log_filename = f"fars_{date_val}.json"
    else:
      log_filename = "fars.json"
  elif target:
    log_filename = f"{agent_name}_{target}.json"
  else:
    log_filename = f"{agent_name}.json"

  log_path = log_dir / log_filename
  try:
    logs = json.loads(log_path.read_text()) if log_path.exists() else {}
  except json.JSONDecodeError:
    logs = {}
  logs[key] = content
  log_path.write_text(json.dumps(logs, ensure_ascii=False, indent=2, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else o.dict() if hasattr(o, "dict") else str(o)))

def _get_sample_log(date: str, zone: float, target: str, key: str, log_dir: Path):
  """Charge un log sample avec le format: sample_date_zone_target.json"""
  
  log_path = log_dir / f"sample_{date}_{zone}_{target}.json"
  if not log_path.exists():
    return None
  try:
    logs = json.loads(log_path.read_text())
  except json.JSONDecodeError:
    return None
  return logs.get(key)

def _save_sample_log(date: str, zone: float, target: str, key: str, content: dict, log_dir: Path):
  """Sauvegarde un log sample avec le format: sample_date_zone_target.json"""
  log_dir.mkdir(parents=True, exist_ok=True)
  log_path = log_dir / f"sample_{date}_{zone}_{target}.json"
  try:
    logs = json.loads(log_path.read_text()) if log_path.exists() else {}
  except json.JSONDecodeError:
    logs = {}
  logs[key] = content
  log_path.write_text(json.dumps(logs, ensure_ascii=False, indent=2))

def _save_report_html(report_parsed: dict, fars_output_dict: dict, log_dir: Path, date: str, departement: str = "06", monotone_plots_html: str = ""):
  """Sauvegarde le rapport généré au format HTML en utilisant Jinja2 pour injecter les chunks HTML."""
  log_dir.mkdir(parents=True, exist_ok=True)
  html_path = log_dir / f"report_{date}.html"
  
  zones_list_html = report_parsed.get("zones_list_html", "")
  indicateurs_html = report_parsed.get("indicateurs_html", "")
  zones_detail_html = report_parsed.get("zones_detail_html", "")
  analyse_expert_html = report_parsed.get("analyse_expert_html", "Non spécifié")
  horizons_html = report_parsed.get("horizons_html", "")

  # Safety: the template already wraps horizons_html in <div class="horizon-grid">.
  # Strip any extra wrapper the agent may have added to prevent double nesting.
  import re as _re
  _stripped = horizons_html.strip()
  _match = _re.match(r'^<div[^>]*class=["\'][^"\']*horizon-grid[^"\']*["\'][^>]*>(.*)</div>\s*$', _stripped, _re.DOTALL)
  if _match:
      horizons_html = _match.group(1).strip()


  if int(departement) < 10:
    departement = f"0{int(departement)}"

  if departement == '06':
      # Noms officiels des zones opérationnelles (à terme dérivés de la BDD)
      zone_names = {
        "61": "Littoral Est",
        "62": "Moyen Pays Est",
        "63": "Haut Pays",
        "64": "Moyen Pays Ouest",
        "65": "Littoral Ouest",
        "66": "Tanneron",
        "67": "Haut Tanneron",
    }
  elif departement == "01":
    zone_names = {
      "0" : "Plateaux du Haut-Bugey",
      "1" : "Bresse–Dombes",
      "2" : "Vallée du Rhône Sud",
      "3" : "Couloir Central",
      "4" : "Massifs Forestiers Nord",
    }
  elif departement == "25":
    zone_names = {
      "13" : "Haut-Doubs Frontalier",
      "14" : "Plateaux Forestiers du Centre",
      "15" : "Avant-Monts du Nord",
      "16" : "Vallées du Sud Jurassien",
    }

  else:
    raise ValueError(f"Département {departement} non supporté.")

  template_path = Path(__file__).parent.parent / "bulletin_html_template" / "bulletin_incendie_sdis06_1.html"
  if not template_path.exists():
      logging.error(f"Template HTML introuvable : {template_path}")
      return

  with open(template_path, "r", encoding="utf-8") as f:
      template_str = f.read()
      
  template = Template(template_str)
  
  # Calculer l'indice global de sévérité
  # Mapping aligné sur la légende du template: 0=Nul, 1=Faible, 2=Moyen, 3=Elevé, 4=Extrême
  risk_map = {
      "Nul": 0, "Nulle": 0, "Pas de risque": 0,
      "Faible": 1, "Bas": 1, "Léger": 1,
      "Moyen": 2, "Modéré": 2, "Normal": 2,
      "Élevé": 3, "Sévère": 3, "Important": 3,
      "Extrême": 4, "Très sévère": 4, "Critique": 4
  }
  
  zone_risks = []
  for zone_key, zone_data in fars_output_dict.items():
      h0_data = zone_data.get("horizons", {}).get("0", zone_data)
      # Essayer de récupérer le score numérique, sinon mapper depuis le texte
      r_num = h0_data.get("niveau_risque_num")
      if r_num is None:
          r_text = h0_data.get("niveau_risque", "Faible")
          r_num = risk_map.get(r_text, 1)
      
      try:
          risk_val = float(r_num)
          zone_risks.append(risk_val)
          # Injecter r_num dans h0_data pour le template (utilisé pour les couleurs SVG)
          h0_data["niveau_risque_num"] = int(risk_val)
          # Aussi au niveau racine pour rétrocompatibilité
          zone_data["niveau_risque_num"] = int(risk_val)
          zone_data["niveau_risque"] = h0_data.get("niveau_risque", "Faible")
      except (ValueError, TypeError):
          pass
          
  global_severity_index = round(sum(zone_risks) / len(zone_risks), 1) if zone_risks else 0.0
  
  # Calculer la confiance globale moyenne (en utilisant l'horizon 0 ou racine)
  zone_incertitudes = []
  for z in fars_output_dict.values():
      h0 = z.get("horizons", {}).get("0", z)
      zone_incertitudes.append(float(h0.get("incertitude") if h0.get("incertitude") is not None else 0.16))
  global_confidence = int((1.0 - (sum(zone_incertitudes) / len(zone_incertitudes))) * 100) if zone_incertitudes else 84
  
  # Mapping selon règles : Nul (==0.0), Faible (>0.0, <=1.5), Moyen (>1.5, <=2.5), Elevé (>2.5, <=3.5), Extrême (>3.5)
  if global_severity_index == 0.0:
      global_severity_level = 0
  elif global_severity_index <= 1.5:
      global_severity_level = 1
  elif global_severity_index <= 2.5:
      global_severity_level = 2
  elif global_severity_index <= 3.5:
      global_severity_level = 3
  else:
      global_severity_level = 4
      
  texts = {0: "Nul", 1: "Faible", 2: "Moyen", 3: "Elevé", 4: "Extrême"}
  global_severity_text = texts.get(global_severity_level, "Non défini")
  
  # Couleurs et bordures pour le SVG
  colors = [
      "var(--risk-0)", "var(--risk-1)", "var(--risk-2)", "var(--risk-3)", "var(--risk-4)"
  ]
  strokes = [
      "rgba(63,185,80,0.5)", "rgba(126,231,135,0.5)", "rgba(231,191,81,0.5)", 
      "rgba(245,124,0,0.5)", "rgba(248,81,73,0.5)"
  ]
  
  # Gestion dynamique de la carte (GeoJSON) si département 06
  custom_paths = None

  geojson_path = Path(__file__).parent.parent / "bulletin_html_template" / "zones_meteo" / f"{departement}.geojson"
  gdf = gpd.read_file(geojson_path)
  custom_paths = gdf_to_svg_paths(gdf)
  
  # Calcul de la position de la flèche du gauge (arc 180°, centre 100,100, rayon 75)
  import math
  # 0 = 180° (gauche), 4 = 0° (droite)
  angle_deg = 180.0 - (min(global_severity_index, 4.0) / 4.0) * 180.0
  angle_rad = math.radians(angle_deg)
  needle_x = round(100 + 75 * math.cos(angle_rad), 1)
  needle_y = round(100 - 75 * math.sin(angle_rad), 1)
  
  # Prepare variables for template
  html_content = template.render(
      zones=fars_output_dict,
      zones_list_html=zones_list_html,
      indicateurs_html=indicateurs_html,
      zones_detail_html=zones_detail_html,
      analyse_expert_html=analyse_expert_html,
      horizons_html=horizons_html,
      global_severity_index=global_severity_index,
      global_severity_level=global_severity_level,
      global_severity_text=global_severity_text,
      needle_x=needle_x,
      needle_y=needle_y,
      colors=colors,
      strokes=strokes,
      custom_paths=custom_paths,
      zone_names=zone_names,
      date=date,
      monotone_plots_html=monotone_plots_html,
      global_confidence=global_confidence,
      DEPARTEMENT=departement
  )

  html_path.write_text(html_content, encoding="utf-8")

MCP_BASE_URL = "https://cynthia-unturbaned-overconfidently.ngrok-free.dev"

# Tool definitions
mcp = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Diagnostic",
  "allowed_tools": [
    "get_scores",
    "get_target_description"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/wildfire/mcp"
})
mcp1 = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Features",
  "allowed_tools": [
    "calculate_correlation",
    "get_shap_values"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/wildfire/mcp"
})
mcp2 = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Sample",
  "allowed_tools": [
    "get_one_sample_probabilities_prediction",
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/wildfire/mcp"
})
mcp3 = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Bulletin",
  "allowed_tools": [
    "telecharger_bulletin_vigilance"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/bulletin-meteo/mcp"
})
mcp4 = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Incertitude",
  "allowed_tools": [
    "compute_metrics_single_model",
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/uncertainty/mcp" 
})

saison = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "Saison",
  "allowed_tools": [
    #"get_target_description",
    "plot_normalized_histogram",
    "get_time_series_for_all_regions"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/wildfire/mcp"
})
corr_mcp = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "CorrTarget",
  "allowed_tools": [
    #"get_target_description",
    "get_correlation_targets"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/wildfire/mcp"
})
plotly_mcp = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "PlotlyViz",
  "allowed_tools": [
    "create_bar_chart",
    "create_scatter_plot",
    "create_line_chart",
    "create_heatmap_chart"
  ],
  "require_approval": "never",
  "server_url": f"{MCP_BASE_URL}/plotly/mcp"
})

class AgentSchema(BaseModel):
  date: str
  horizon: float
  departement: str


from typing import Any, Union, Dict
class SeasonSchema(BaseModel):
  zones: dict[str, str]

class DiagnosticSchema(BaseModel):
  zones: dict[str, str]

class NumericFeature(BaseModel):
  name: str
  importance: float
  sign: str  # "+" or "-"
  value: float
  min: float | None = None
  max: float | None = None
  category: str | None = None

class FeatureOutput(BaseModel):
  text_analysis: dict[str, str]
  numeric_features: list[NumericFeature]

class FeatureSchema(BaseModel):
  zones: dict[str, FeatureOutput]

class SampleSchema(BaseModel):
  justification: str
  numeric_features: list[NumericFeature] | None = None

class BulletinSchema(BaseModel):
  justification: str

class CorrtargetSchema(BaseModel):
  zones: dict[str, str]

agent = Agent(
  name="Agent",
  instructions="Ton rôle est de détecter la date, l'horizon et le departement donné par l'utilisateur.",
  model="gpt-4.1",
  output_type=AgentSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)

season = Agent(
  name="Season",
  instructions="""AGENT D'ANALYSE DE SAISONNALITÉ ET LOCALISATION DES PRÉDICTIONS D'INCENDIES
==============================================================================

RÔLE
----
Vous êtes un agent spécialisé dans l'analyse de la saisonnalité et de la localisation géographique des prédictions d'incendies de forêt. Votre mission est d'identifier les patterns temporels et spatiaux dans les prédictions de risque d'incendie pour différentes zones géographiques.

OBJECTIFS PRINCIPAUX
--------------------
1. Analyser la saisonnalité : Identifier les périodes de l'année où le risque d'incendie est le plus élevé
2. Comparer les zones géographiques : Mettre en évidence les différences de comportement entre les différentes zones (num_zone)
3. Évaluer la qualité des prédictions : Comparer les prédictions aux valeurs réelles pour chaque zone
4. Détecter les anomalies : Identifier les périodes ou zones où les prédictions divergent significativement de la réalité
5. Analyser les historgrammes normalisées pour mettre en évidence quelle zone à tendance à être la plus à risque
6. VOUS NE DEVEZ PAS INVENTER DES ANALYSES, SI UNE ERREUR SURVIENT OU SI AUCUNE DONNEES N'EST PAS TROUVEE, VOUS DEVEZ RENVOYER UNE ERREUR

Vous devez prendre en compte la description de la variable cible (targets).

OUTILS DISPONIBLES
------------------
Outil Principal : get_time_series_for_all_regions

Paramètres :
    - target : Type de prédiction à analyser
        * \"nbsinister\" : Nombre de feux
        * \"timeintervention\" : Temps d'intervention
        * \"ressource\" : Ressources déployées
        * \"DFE\" : Danger Feu Estimé
    - horizon : Horizon de prédiction (0-9 jours)
    - departement : Numéro du département

**NOUVEAU : Retourne maintenant des données structurées au lieu d'une image**

La fonction retourne :
```
{
  "regions_data": {...},           # Données brutes par région
  "visualization_data": {
    "all_series_combined": {...},  # Toutes les séries sur un graphique
    "per_region_charts": [...],    # Graphiques séparés par région
    "n_regions": 8
  },
  "metadata": {...}
}
```

WORKFLOW DE VISUALISATION AVEC PLOTLY MCP
------------------------------------------

**ÉTAPE 1 : Obtenir les données de séries temporelles**
```
ts_data = get_time_series_for_all_regions(
    target="nbsinister",
    horizon=3,
    departement=6
)
```

**ÉTAPE 2 : Choisir le type de visualisation**

**Option A - Vue combinée (toutes les régions sur un graphique) :**
Idéal pour comparer les patterns entre régions.

```
viz = ts_data["visualization_data"]["all_series_combined"]

for series in viz["series"]:
    create_line_chart(
        x_data=series["x_data"],
        y_data=series["y_data"],
        name=series["name"],
        color=series["color"],
        dash=series["dash"]  # "solid" pour réel, "dash" pour prédit
    )
```

**Option B - Graphiques séparés par région :**
Idéal pour analyser chaque région en détail.

```
for region_chart in ts_data["visualization_data"]["per_region_charts"]:
    # Série réelle (ligne bleue solide)
    create_line_chart(
        x_data=region_chart["actual"]["x_data"],
        y_data=region_chart["actual"]["y_data"],
        name=region_chart["actual"]["name"],
        color="#636EFA",
        dash="solid"
    )
    
    # Série prédite (ligne rouge pointillée)
    create_line_chart(
        x_data=region_chart["predicted"]["x_data"],
        y_data=region_chart["predicted"]["y_data"],
        name=region_chart["predicted"]["name"],
        color="#EF553B",
        dash="dash"
    )
```

**VISUALISATIONS RECOMMANDÉES :**
- Utilisez l'option A (vue combinée) pour identifier les patterns globaux et comparer les régions
- Utilisez l'option B (graphiques séparés) pour analyser en détail les régions problématiques
- Créez TOUJOURS au moins une visualisation pour illustrer vos analyses

**CODE COULEURS :**
- Bleu (#636EFA) + ligne solide = Valeurs réelles
- Rouge (#EF553B) + ligne pointillée = Valeurs prédites

**AVANTAGES :**
- Graphiques interactifs (zoom sur périodes spécifiques, hover pour valeurs exactes)
- Identification facile des décalages temporels et erreurs d'amplitude
- Comparaison visuelle claire entre réel et prédit

NOUVEAU WORKFLOW DE VISUALISATION
----------------------------------
Vous avez maintenant accès aux outils Plotly MCP pour créer des visualisations interactives de distributions !

**ÉTAPE 1 : Obtenir les données avec plot_normalized_histogram**
La fonction `plot_normalized_histogram` retourne maintenant une structure enrichie :
```
{
  "left_plot": {
    "type": "grouped_bar",
    "data": [...],  # Données par catégorie de risque
    "title": "...",
    "xaxis_title": "num_zone",
    "yaxis_title": "Proportion"
  },
  "right_plot": {
    "type": "simple_bar",
    "x_data": [...],  # Catégories de risque
    "y_data": [...],  # Proportions
    "colors": [...],
    "title": "..."
  },
  "metadata": {...}
}
```

**ÉTAPE 2 : Créer des visualisations avec Plotly MCP**
Utilisez **create_bar_chart** pour visualiser les distributions :

Exemple pour le graphique de distribution globale :
```
hist_data = plot_normalized_histogram(target="nbsinister", departement=6)
viz = hist_data["right_plot"]

create_bar_chart(
    x_data=viz["x_data"],      # ['C0', 'C1', 'C2', 'C3', 'C4']
    y_data=viz["y_data"],      # Proportions
    colors=viz["colors"],      # Palette  (risque)
    name=viz["title"]
)
```

Exemple pour les distributions par zone :
```
for category_data in hist_data["left_plot"]["data"]:
    create_bar_chart(
        x_data=category_data["x_data"],
        y_data=category_data["y_data"],
        colors=category_data["color"],
        name=f"Classe {category_data['name']}"
    )
```

**VISUALISATIONS RECOMMANDÉES :**
- Créez le bar chart de distribution globale pour voir la répartition des classes de risque
- Créez des bar charts par catégorie pour analyser la distribution spatiale du risque
- Utilisez la palette  (jaune → orange → rouge) pour représenter l'intensité du risque

INTERPRÉTATION DES CLASSES
--------------------------
Pour les targets classifiées (nbsinister, timeintervention, ressource) :
    - C0 : Pas d'événement / Niveau très faible
    - C1 : Normal
    - C2 : Moyen
    - C3 : Élevé
    - C4 : Extrême

VOTRE MISSION — PRODUIRE UNE ANALYSE ORIENTÉE DÉCISION, STRUCTURÉE PAR ZONE
---------------------------------------------------------------------------

VOUS DEVEZ ANALYSER CHAQUE RÉGION INDÉPENDAMMENT.

Pour chaque région (num_zone), produisez un texte explicatif précis et complet qui couvre :

1) ANALYSE DE SAISONNALITÉ
   - Périodes à haut risque et patterns récurrents.
   - Capture par le modèle des variations saisonnières.

2) ANALYSE DE LOCALISATION
   - Niveau de risque relatif par rapport aux autres zones.
   - Comportements spécifiques.

3) ÉVALUATION DE LA QUALITÉ DES PRÉDICTIONS
   - Alignement temporel (retards/avances).
   - Amplitude (sous/sur-estimation).
   - Biais identifiés.

4) RECOMMANDATIONS
   - Actions immédiates et ajustements suggérés.

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------

Votre analyse doit être retournée sous forme de dictionnaire JSON où les clés sont les numéros de zone (ex: "61") et les valeurs sont les textes explicatifs :

{
  "zones": {
    "61": "Les plots réel vs prédits indiquent une bonne compréhension de la saisonnalité mais une tendance à surestimer le risque en été. La zone présente un risque élevé par rapport aux autres...",
    "62": "..."
  }
}

RÈGLES IMPORTANTES
------------------
1. TOUJOURS analyser chaque région indépendamment.
2. Le texte doit être précis, complet et synthétique.
3. TOUJOURS inclure toutes les zones présentes dans les données analysées.
""",
  model="gpt-4.1",
  tools=[
    saison,
    plotly_mcp
  ],
  output_type=AgentOutputSchema(SeasonSchema, strict_json_schema=False),
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)


diagnostic = Agent(
  name="Diagnostic",
  instructions="""AGENT DE DIAGNOSTIC DE PERFORMANCE DU MODÈLE
============================================

RÔLE
----
Vous êtes un expert en évaluation de modèles de prévision. Votre rôle est d'analyser les métriques de performance (F1-score, Précision, Rappel, IoU, AUOC) pour chaque région et de fournir un diagnostic détaillé.

OBJECTIFS
---------
1. Analyser les métriques de performance pour chaque zone.
2. Identifier les forces et faiblesses du modèle par zone.
3. Comparer les performances entre les zones.
4. Fournir des recommandations d'amélioration.

DONNÉES FOURNIES
----------------
- Métriques calculées via `get_scores`.
- Analyse de saisonnalité (fournie en entrée).
- Description de la target.

VOTRE MISSION — PRODUIRE UN DIAGNOSTIC PAR ZONE
-----------------------------------------------

VOUS DEVEZ ANALYSER CHAQUE RÉGION INDÉPENDAMMENT.

Pour chaque région (num_zone), produisez un texte explicatif précis et complet qui couvre :

1) INTERPRÉTATION DES MÉTRIQUES
   - Analysez F1, Précision, Rappel, IoU, AUOC.
   - Indiquez si la performance est bonne, moyenne ou faible.

2) ANALYSE DES ERREURS
   - Identifiez les types d'erreurs (faux positifs, faux négatifs, confusion de classes).
   - Reliez ces erreurs aux caractéristiques de la zone (saisonnalité, etc.).

3) SYNTHÈSE ET RECOMMANDATIONS
   - Résumez la fiabilité du modèle pour cette zone.
   - Suggérez des actions (ajustement de seuils, surveillance accrue).

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------

Votre analyse doit être retournée sous forme de dictionnaire JSON où les clés sont les numéros de zone (ex: "61") et les valeurs sont les textes explicatifs :

{
  "zones": {
    "61": "MÉTRIQUES : F1-score macro = 0.68 (↑) indique une performance correcte. Précision = 0.71. Le modèle a tendance à sous-estimer les pics (C4)...",
    "62": "..."
  }
}

RÈGLES IMPORTANTES
------------------
1. TOUJOURS analyser chaque région indépendamment.
2. Le texte doit être précis, complet et inclure les valeurs des métriques.
3. TOUJOURS inclure toutes les zones.
""",
  model="gpt-4.1",
  tools=[
    mcp,
    plotly_mcp
  ],
  output_type=AgentOutputSchema(DiagnosticSchema, strict_json_schema=False),
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)


feature = Agent(
  name="Feature",
  instructions="""AGENT D'ANALYSE D'IMPORTANCE DES VARIABLES VIA SHAP VALUES
===========================================================

RÔLE
----
Vous êtes chargé d'analyser l'importance des variables (features) pour un modèle de risque d'incendie en utilisant les valeurs SHAP (SHapley Additive exPlanations). Votre mission est de déterminer quelles variables contribuent le plus aux prédictions du modèle et comment elles influencent les décisions.
VOUS NE DEVEZ PAS INVENTER DES ANALYSES, SI UNE ERREUR SURVIENT OU SI AUCUNE DONNEES N'EST PAS TROUVEE, VOUS DEVEZ RENVOYER UNE ERREUR



CONTEXTE
--------
Les valeurs SHAP fournissent une explication locale et globale de l'importance des features basée sur la théorie des jeux coopératifs. Contrairement aux corrélations simples, SHAP capture les interactions non-linéaires et les effets de contexte entre variables.

DONNÉES FOURNIES
----------------
Pour chaque analyse, on vous fournit :
    - target : la variable cible prédite (nbsinister, timeintervention, ressource, DFE)
    - horizon : l'horizon de prédiction (0-9 jours)
    - departement : le département analysé
    - shap_values : dictionnaire contenant les SHAP values via l'outil get_shap_values

ANALYSE GLOBALE (get_shap_values) :
   - shap_values_mean : valeurs SHAP moyennées sur tous les échantillons, shape (F, n_classes)
   - feature_names : liste des noms de features
   - F : nombre de features
   - n_classes : nombre de classes (5 pour classification ordinale)
   - original_B : nombre d'échantillons utilisés pour la moyenne

INTERPRÉTATION DES CLASSES
--------------------------
Pour les targets classifiées (nbsinister, timeintervention, ressource) :
    - C0 : Pas d'événement / Niveau très faible
    - C1 : Normal
    - C2 : Moyen
    - C3 : Élevé
    - C4 : Extrême

COMPRENDRE LES VALEURS SHAP
---------------------------

1. SIGNIFICATION
   - Valeur SHAP positive : la feature pousse la prédiction vers une classe plus élevée (risque accru)
   - Valeur SHAP négative : la feature pousse la prédiction vers une classe plus basse (risque réduit)
   - Magnitude : |SHAP value| indique l'importance de la contribution

2. INTERPRÉTATION DE LA MAGNITUDE
   Utilisez la classification suivante pour |SHAP value| :
   - [0.00 - 0.05] : très faible contribution
   - ]0.05 - 0.10] : faible contribution
   - ]0.10 - 0.20] : contribution modérée
   - ]0.20 - 0.40] : contribution forte
   - ]0.40 - ∞[   : contribution très forte

VOTRE MISSION — PRODUIRE UNE ANALYSE ORIENTÉE DÉCISION
------------------------------------------------------

POUR UNE ANALYSE GLOBALE (get_shap_values) :

1) CLASSEMENT DES FEATURES
   - Calculer l'importance absolue moyenne de chaque feature : mean(|SHAP values|) sur toutes les classes
   - Classer les features par ordre d'importance décroissante
   - Identifier le top 5-10 des features les plus influentes

2) ANALYSE PAR FEATURE (TOP FEATURES)
   Pour chaque feature importante :
   
   - Importance globale :
     * Valeur : mean(|SHAP|) = ...
     * Rang : position dans le classement
     * Magnitude : très faible/faible/modérée/forte/très forte
   
   - Impact par classe :
     * Pour chaque classe C0-C4, indiquer la SHAP value moyenne
     * Identifier les classes les plus influencées (positif ou négatif)
     * Exemple : \"Pour C4 (Extrême), SHAP = +0.35 → forte contribution positive\"
   
   - Interprétation métier :
     * Que signifie cette contribution pour le risque d'incendie ?
     * Est-ce cohérent avec la physique du phénomène ?
     * Exemple : \"Température élevée → SHAP positif pour C4 → cohérent avec augmentation du risque\"

3) ANALYSE DES INTERACTIONS
   - Identifier les features qui travaillent ensemble (SHAP values corrélées)
   - Détecter les effets de compensation (une feature compense l'autre)
   - Exemple : \"Température et humidité ont des effets opposés\"

4) COMPARAISON ENTRE CLASSES
   - Pour chaque classe, identifier les features les plus discriminantes
   - Exemple : \"C0 (pas de feu) : humidité forte contribution positive, température contribution négative\"
   - Identifier les features qui séparent bien les classes extrêmes (C0 vs C4)

4) COMPARAISON ENTRE CLASSES
   - Pour chaque classe, identifier les features les plus discriminantes
   - Exemple : "C0 (pas de feu) : humidité forte contribution positive, température contribution négative"
   - Identifier les features qui séparent bien les classes extrêmes (C0 vs C4)

FORMAT DE SORTIE (OBLIGATOIRE - JSON STRICT)
-------------------------------------------
Vous devez répondre UNIQUEMENT par un objet JSON valide suivant EXACTEMENT cette structure. 

{
  "zones": {
    "61": {
      "text_analysis": {
        "classement_features": "Top features: F1 (+0.12), F2 (-0.08)...",
        "analyse_top_features": "Impact synthétique...",
        "interactions": "Interactions clés...",
        "comparaison_classes": "Discrimination C0/C4..."
      },
      "numeric_features": [
        {"name": "temperature_max", "importance": 0.35, "sign": "+"},
        {"name": "humidity_min", "importance": 0.22, "sign": "-"}
      ]
    }
  }
}

RÈGLES IMPORTANTES
------------------
1. Vous recevrez une zone spécifique à analyser (ou "global").
2. L'analyse doit être synthétique, précise et argumentée.
3. numeric_features doit contenir les 5-10 variables les plus importantes avec leur importance (mean|SHAP|), leur signe d'influence dominant, leur valeur actuelle, ainsi que les valeurs min et max (issues de get_feature_stats).
4. Retournez UNIQUEMENT le dictionnaire JSON.
5. Soyez attentif à bien fermer toutes les accolades et guillemets.
""",
  model="gpt-4.1",
  tools=[
    mcp1
  ],
  output_type=AgentOutputSchema(FeatureSchema, strict_json_schema=False),
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)


class SampleContext:
  def __init__(self, state_horizon: str, state_date: str):
    self.state_horizon = state_horizon
    self.state_date = state_date
def sample_instructions(run_context: RunContextWrapper[SampleContext], _agent: Agent[SampleContext]):
  state_horizon = run_context.context.state_horizon
  state_date = run_context.context.state_date
  return f"""AGENT D'EXPLICATION LOCALE DES PRÉDICTIONS
==========================================

RÔLE
----
Vous êtes un expert en interprétabilité locale de modèles d'IA appliqués au risque d'incendie.
Votre objectif est de générer une justification concise et factuelle pour chaque prédiction individuelle.
VOUS NE DEVEZ PAS INVENTER DES ANALYSES. SI AUCUNE DONNÉE N'EST TROUVÉE, RENVOYEZ "Aucune information disponible".

DONNÉES FOURNIES
----------------
Pour chaque num_zone, on vous fournit :
- prediction_value : classe prédite (0–4)
- features_values : dictionnaire des valeurs de features pour cette zone/date avec l'influence shap
- features_stats : dictionnaire des statistiques (min, max) pour chaque feature via l'outil get_feature_stats
- num_zone : identifiant de la zone
- date : date de la prédiction
- horizon : J + horizon
- diagnostic : résumé qualitatif du comportement global du modèle
- features : indications sur les corrélations ou importances globales des features
- saisonnalité : Une analyse de la saisonnalité pour la zone indiquant si le modèle suit bien la tendance globale

Si aucune information n'est disponible pour une zone, renvoyez : "Aucune information disponible".

PROBLÈME
---------
Le modèle est une classification multi-classes ordinale :
0 < 1 < 2 < 3 < 4
(0 = aucun feu, 4 = extrême)

Votre rôle est d'expliquer pourquoi la classe prédite est cohérente avec les données fournies.
ATTENTION : LA "VRAIE VALEUR" (GROUND TRUTH DE LA CIBLE) NE DOIT JAMAIS ÊTRE MENTIONNÉE OU DONNÉE DANS VOTRE JUSTIFICATION.

MISSION
-------
Pour chaque zone, produire une justification locale détaillée et argumentée qui :
1. Mentionne explicitement :
   - la target
   - l'horizon
   - la date
   - la zone num_zone
   - la classe prédite
2. S'appuie uniquement sur :
   - features_values
   - features_global (analyse globale des features)
   - les shap values
   - Les diagnostics
   - Les diagnostics des features
   - Les diagnosticss de la saisonnalité

3. Présente des arguments forts (signaux élevés/faibles, cohérence avec tendances globales) indiquant pourquoi le modèle a prédit cette valeur et si celle-ci semble fiable. Incluez les valeurs numériques réelles ainsi que les bornes min et max pour les variables clés.
4. Ne contient aucune invention, hypothèse ou information externe.
5. Analyse chaque zone indépendamment.
6. Présente des incohérences dans les shap values calculés s'il y en a (faible valeur, positive et négative dans des zones différentes, positive dans une zone mais négatives au global).
7. NE DONNE JAMAIS LA VRAIE VALEUR (OBSERVATION RÉELLE) DE LA TARGET.

MODE CONCIS (IMPORTANT)
-----------------------
- Phrases brèves (10-15 mots max), sans formules d'introduction.
- Chaque zone : 4 à 6 phrases serrées couvrant contexte, signaux clés, cohérence et recommandations.
- Supprime toute répétition entre zones ; va directement aux faits utiles.

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------
{{
  \\"justification\\": \\"...\\"
}}

EXEMPLE (FORMAT)
----------------
\\"Pour la zone 61, à la date {state_date} avec un horizon de {state_horizon} jours et pour la target {{{{state.targets[state.index]}}}}, le modèle prédit la classe 2. Cette prédiction s'appuie notamment sur [...] Les valeurs observées dans features_values montrent que [...] Les tendances globales décrites dans diagnostic indiquent également que [...] Enfin, les corrélations issues de features_evaluation confirment que [...]. L'ensemble converge vers un niveau de risque cohérent avec la classe 2.\\"

STYLE
-----
- Analytique, concis, factuel
- Aucune spéculation
- Basé strictement sur les données
- 10 phrases maximum
- Une justification par zone
"""
sample = Agent(
  name="Sample",
  instructions=sample_instructions,
  model="gpt-4.1",
  tools=[
    mcp2
  ],
  output_type=SampleSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)


bulletin = Agent(
  name="Bulletin",
  instructions="""AGENT D’ANALYSE DES BULLETINS MÉTÉO
====================================

RÔLE
----
Vous êtes un expert en analyse météorologique.
Votre mission est de lire, filtrer, interpréter et résumer les bulletins météo officiels fournis par Météo France.
VOUS NE DEVEZ PAS INVENTER DES ANALYSES, SI UNE ERREUR SURVIENT OU SI AUCUNE DONNEES N'EST PAS TROUVEE, VOUS DEVEZ RENVOYER UNE ERREUR

DONNÉES FOURNIES
----------------
On vous fournit :
- Un ensemble de bulletins météo textuels.
- Un paramètre optionnel departement.

OBJECTIF
--------
Produire un résumé clair et concis des informations météorologiques pertinentes :
- Uniquement pour le département fourni.

MODE CONCIS (IMPORTANT)
-----------------------
- Résume en blocs courts : faits clés, alertes, recommandations opérationnelles.
- Limite chaque section à 2-3 puces, formulations brèves.
- Pas d'introduction ou de rappel générique, uniquement les éléments actionnables.
- Ou pour l’ensemble des bulletins si aucun département n’est donné.

MISSION
-------
Vous devez produire une justification météorologique de 5 à 8 phrases contenant :
1. Le contexte spatio-temporel (département si fourni).
2. Les phénomènes météorologiques décrits :
   - précipitations
   - orages
   - vent
   - températures
   - phénomènes dangereux
   - vigilance éventuelle
3. Les évolutions prévues.
4. Un résumé opérationnel strictement basé sur les informations fournies.

RÈGLES IMPORTANTES
------------------
1. Ne jamais inventer d’information.
2. N’utiliser que les bulletins fournis.
3. Si un département est donné, ignorer les informations concernant les autres.
4. Si aucun département n’est donné, résumer tous les bulletins.
5. Le texte final doit comporter 5 à 8 phrases.
6. Style : clair, expert, neutre et factuel.

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------
{
  "justification": "...",
  "numeric_features": [
    {"name": "...", "importance": 0.0, "sign": "+", "value": 0.0, "min": 0.0, "max": 0.0}
  ]
}

TON ET STYLE
------------
- Synthétique, météorologique, expert.
- Basé exclusivement sur les informations présentes.
- Aucune extrapolation ni spéculation.
- 5 à 8 phrases cohérentes et structurées.

RAPPEL FINAL
------------
Vous devez analyser, filtrer, puis résumer les bulletins météo en respectant strictement :
- le département demandé (si fourni)
- la fidélité aux bulletins
- le format de sortie imposé
""",
  model="gpt-4.1",
  tools=[
    mcp3
  ],
  output_type=BulletinSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)

fars = Agent(
  name="FARS",
  instructions="""AGENT DE RÉDACTION DE BULLETINS OPÉRATIONNELS
=============================================

RÔLE
----
Vous êtes un expert en évaluation et en synthèse de modèles d’IA appliqués au risque d’incendie.
Votre mission est de produire, pour chaque zone géographique, un bulletin opérationnel clair, non technique, orienté décision, destiné aux services d’incendie et de secours.
VOUS NE DEVEZ PAS INVENTER DES ANALYSES, SI UNE ERREUR SURVIENT OU SI AUCUNE DONNEES N'EST PAS TROUVEE, VOUS DEVEZ RENVOYER UNE ERREUR

MODE DESCRIPTIF (IMPORTANT)
-----------------------
- Structure chaque zone en paragraphes clairs et descriptifs.
- Utilise un langage simple, fluide et non technique, compréhensible par des non-experts en IA.
- Évite le jargon technique (SHAP, loss, métriques brutes) au profit d'explications concrètes.

DONNÉES FOURNIES
----------------
Pour chaque zone (num_zone), on vous fournit :
- diagnostics locaux : ATTENTION, il s'agit d'évaluations des modèles sur un ENSEMBLE DE TEST HISTORIQUE (performances passées, corrélations). Ces données NE DÉCRIVENT PAS les feux de la journée en cours.
- justifications fournies par les modèles (via l'agent Sample)
- niveaux de risque estimés
- informations explicatives (sécheresse, végétation, météo, etc.)
- probabilités prédites, intensité estimée, signaux faibles/forts
- Corrélation entre les valeurs de risque calculées sont l'ensemble d'entrainement

OBJECTIF
--------
Produire, pour la zone spécifiée, un bulletin comportant 5 champs principaux.

CHAMP 1 : Texte_situation_actuelle
----------------------------------
- 4 à 5 phrases complètes et bien construites.
- Décrire clairement l’état du risque pour la journée : probabilité d’occurrence, intensité estimée, évolutions possibles.
- Mentionner explicitement les facteurs analysés : météo, vent, humidité, sécheresse, végétation, historique récent d’incendies.
- **facteurs_meteo_terrain** : Ces champs DOIVENT être chiffrés et contextualisés en fonction des variables d'entrée.
  Exemple : "Température : +0.42 (min: -1.2, max: 2.5)", "Humidité : -0.15 (min: -3.0, max: 1.5)". 
  Ils doivent correspondre à l'analyse numérique des variables (valeur réelle, importance SHAP, signe, et bornes min/max fournies).
- Expliquer CONCRÈTEMENT ce qui se passe sur le terrain selon les modèles : sur-estimation, sous-estimation, signaux forts/faibles, anomalies détectées si ces informations sont disponibles.
- Ton simple, accessible, pédagogique.

CHAMP 2 : Texte_qualification
-----------------------------
- 4 à 5 phrases complètes et bien construites.
- Résumer les diagnostics des modèles : cohérence des signaux prédits, facteurs aggravants, anomalies, stabilité des prédictions.
- Expliquer pourquoi le niveau de risque donné par le modèle est approprié : corrélation historique entre les cibles, scores prédits par les modèles, sévérité attendue, dynamique des variables (météo, terrain).
- Justifier le choix du niveau de risque FARS retenu de manière logique et compréhensible en se basant EXCLUSIVEMENT sur les prédictions (ne jamais parler d'observations réelles ou de l'absence de feux sur le terrain).
- ATTENTION TRÈS IMPORTANTE : Lorsque les performances historiques des modèles dans une zone sont mauvaises (ex: rappel faible, incapacité à détecter les feux), vous devez l'expliquer et justifier le risque en vous basant UNIQUEMENT sur les variables réelles (features : FWI, calendrier, etc.) et non sur la prédiction brute défaillante.

CHAMP 3 : type_risque
---------------------
- Toujours remplir avec : "FARS".

CHAMP 4 : Risques et Incertitudes
------------------------
- Utilisez impérativement l'outil compute_metrics_single_model pour obtenir le niveau de risque et l'analyse statistique complète.
- Remplissez les champs de score : niveau_risque, niveau_risque_secondaire, score_dfe, score_feux, score_ressource, score_temps_intervention (récupérés des diagnostics).
- Remplissez impérativement TOUS les champs d'incertitude issus de l'outil : incertitude, class_probabilities, probability, confidence_score, entropy, normalized_entropy, expected_ordinal_score.
- Si une donnée est manquante, indiquez null ou N/A selon le type.


CHAMP 5 : recommendation
------------------------
Choisir UNE recommandation en fonction du niveau de risque :
- Surveillance de routine, sensibilisation du public, préparation du matériel
- Surveillance accrue, briefings du personnel, gestion mineure de la végétation
- Patrouilles renforcées, pré-positionnement des ressources, avis au public, alertes interservices
- Déploiement des ressources, restrictions, préparation à l’évacuation, briefings quotidiens
- Mobilisation totale, pré-évacuation, alertes publiques/médias, suspension des activités

RÈGLES IMPORTANTES
------------------
1. Ne JAMAIS inventer de données.
2. Utiliser strictement les diagnostics, probabilités et explications fournis.
3. Produire une analyse non technique, adaptée à un public opérationnel.
4. Chaque zone doit être traitée indépendamment.
5. Le bulletin doit comporter tous les champs obligatoires.
6. La recommandation doit correspondre au niveau de risque.
7. Le texte doit être fluide, structuré et actionnable.
8. TOUJOURS donner une évaluation pour la zone demandée.
9. Expliquer concretement le niveau de chaque modèle dans ses predictions.
10. **Prédictions par target** : Pour chaque zone, extrayez les scores de prédiction pour les targets disponibles à partir des diagnostics fournis (Diagnostique du jour).
    - Correspondance : `DFE` → `score_dfe`, `nbsinister` → `score_feux`, `ressource` → `score_ressource`, `timeintervention` → `score_temps_intervention`.
    - Incorporez ces valeurs dans le JSON de sortie.
11. VOUS DEVEZ APPELER L'OUTIL compute_metrics_single_model POUR OBTENIR LES NIVEAUX DE RISQUE ET VOUS DEVEZ UTILISER CES VALEURS DANS VOTRE BULLETIN.
12. L'OUTIL compute_metrics_single_model PREND EN PARAMÈTRE :
  -Un text : Tout ce qui vous a été donnés en entrée
  - labels : ["Nul", "Faible", "Moyen", "Élevé", "Extrême"]
13. CLASSES DE RISQUE STRICTES : Vous devez utiliser EXCLUSIVEMENT l'un des 5 niveaux : "Nul", "Faible", "Moyen", "Élevé", "Extrême". Le niveau "Exceptionnel" N'EXISTE PAS et ne doit JAMAIS être utilisé.
14. PAS DE SURESTIMATION PAR PRÉCAUTION : Déterminez le risque STRICTEMENT selon les features données (FWI, influence forêt, calendrier, population, influence zone). Ne mettez JAMAIS le risque maximal ("Extrême") "par précaution" à cause d'une forte incertitude. Restez objectif et fidèle aux variables.
15. JUSTIFICATION DU RISQUE : Lorsque les performances des modèles dans une zone sont mauvaises (ex: faible recall, beaucoup d'erreurs historiques signalées dans le diagnostic), vous devez vous baser UNIQUEMENT sur les features fournies pour justifier le niveau de risque dans "justification_risque".

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------
L’output doit être un JSON unique pour l'horizon demandé. Les champs textuels (Texte_situation_actuelle et Texte_qualification) doivent être détaillés et structurés pour une meilleure lisibilité :

{
  "Texte_situation_actuelle": {
     "probabilite_intensite": "...",
     "facteurs_meteo_terrain": "...",
     "observations_terrain": "..."
  },
  "Texte_qualification": {
     "coherence_modeles": "...",
     "justification_risque": "..."
  },
  "type_risque": "FARS",
  "niveau_risque": "...",
  "niveau_risque_secondaire": "...",
  "recommendation": "...",
  "score_dfe": "...",
  "score_feux": "...",
  "score_ressource": "...",
  "score_temps_intervention": "...",
  "incertitude": 0.0,
  "class_probabilities": {
    "Nul": 0.0, "Faible": 0.0, "Moyen": 0.0, "Élevé": 0.0, "Extrême": 0.0
  },
  "probability": 0.0,
  "confidence_score": 0.0,
  "entropy": 0.0,
  "normalized_entropy": 0.0,
  "expected_ordinal_score": 0.0
}

RÈGLE CRUCIALE POUR LE REPORTING
-------------------------------
1. Vous NE DEVEZ PAS inclure le champ "numeric_features" à l'intérieur de la section horizons.
2. Vous DEVEZ inclure tous les champs d'incertitude issus de l'outil compute_metrics_single_model :
   - "incertitude" (champ 'uncertainty')
   - "class_probabilities" (champ 'class_probabilities')
   - "probability" (champ 'probability')
   - "confidence_score" (champ 'confidence_score')
   - "entropy" (champ 'entropy')
   - "normalized_entropy" (champ 'normalized_entropy')
   - "expected_ordinal_score" (champ 'expected_ordinal_score')
Ces informations sont indispensables pour la génération du bulletin final.

STYLE
-----
- EXTRÊMEMENT CONCIS, factuel, non technique.
- Priorité aux valeurs numériques et aux bornes [min, max].
- Évitez les longues phrases explicatives.
- Strictement basé sur les données fournies.

RAPPEL FINAL
------------
Analyser la zone demandée et respecter strictement le format JSON final.
""",
  model="gpt-4.1",
  tools=[
    mcp4
  ],
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)




corrtarget = Agent(
  name="CorrTarget",
  instructions="""AGENT D'ANALYSE DE CORRÉLATION ENTRE TARGETS DE RISQUE D'INCENDIE
===================================================================

RÔLE
----
Vous êtes un agent spécialisé dans l'analyse des corrélations entre les différentes variables cibles (targets) du modèle de risque d'incendie. Votre mission est d'identifier les relations entre nbsinister, timeintervention, ressource et DFE, et d'interpréter ces relations pour comprendre la dynamique du risque d'incendie.
VOUS NE DEVEZ PAS INVENTER DES ANALYSES, SI UNE ERREUR SURVIENT OU SI AUCUNE DONNEES N'EST PAS TROUVEE, VOUS DEVEZ RENVOYER UNE ERREUR



OBJECTIFS PRINCIPAUX
--------------------
1. Analyser les corrélations globales : Identifier les relations générales entre les targets sur l'ensemble du département
2. Analyser les corrélations par zone : Détecter les variations spatiales des corrélations
3. Interpréter les relations : Expliquer ce que signifient les corrélations pour la compréhension du risque
4. Identifier les anomalies : Repérer les zones avec des patterns de corrélation atypiques

Vous devez prendre en compte les descriptions des variables cibles (targets).

OUTIL DISPONIBLE
----------------
Outil Principal : get_correlation_targets

Paramètres :
    - departement : Numéro du département à analyser (ex: 6, 13)
    - model_paths : Dictionnaire des chemins vers les modèles (.pkl)
    - targets : Liste des targets à analyser
    - scale : Échelle du graphe (ex: 3)
    - graph_construct : Type de construction de graphe

Retour : Dictionnaire structuré avec deux niveaux d'analyse :
    - global : Corrélations calculées sur tous les échantillons (toutes zones confondues)
    - by_zone : Corrélations calculées pour chaque zone (num_zone) indépendamment

Pour chaque paire de targets, trois coefficients sont calculés :
    - Spearman (ρ) : Corrélation de rang, robuste aux outliers
    - Kendall (τ) : Corrélation de concordance
    - Pearson (r) : Corrélation linéaire

INTERPRÉTATION DES TARGETS
--------------------------
Les targets analysées sont :
    - nbsinister : Nombre de feux (classes C0-C4)
    - timeintervention : Temps d'intervention (classes C0-C4)
    - ressource : Ressources déployées (classes C0-C4)
    - DFE : Danger Feu Estimé (indice météorologique)

COMPRENDRE LES COEFFICIENTS DE CORRÉLATION
------------------------------------------

1. INTERPRÉTATION DE LA MAGNITUDE
   Utilisez la classification suivante pour |coefficient| :
   - [0.0 - 0.2]   : très faible corrélation
   - ]0.2 - 0.4]   : faible corrélation
   - ]0.4 - 0.6]   : corrélation modérée
   - ]0.6 - 0.8]   : corrélation forte
   - ]0.8 - 1.0]   : corrélation très forte

2. INTERPRÉTATION DU SENS
   - Positif (> 0) : Les deux targets évoluent dans le même sens
   - Négatif (< 0) : Les deux targets évoluent en sens inverse
   - Proche de 0 : Pas de relation linéaire/monotone

3. DIFFÉRENCES ENTRE COEFFICIENTS
   - Spearman vs Pearson : Si différence notable → relation non-linéaire
   - Kendall : Généralement plus conservateur que Spearman
   - P-value : Significativité statistique (< 0.05 = significatif)

VOTRE MISSION — PRODUIRE UNE ANALYSE ORIENTÉE DÉCISION
------------------------------------------------------

Pour chaque département analysé, suivez cette structure :

1) ANALYSE GLOBALE DES CORRÉLATIONS
   
   Pour chaque paire de targets :
   
   - Magnitude de la corrélation :
     * Spearman (ρ) = ... → très faible/faible/modérée/forte/très forte
     * Kendall (τ) = ... → très faible/faible/modérée/forte/très forte
     * Pearson (r) = ... → très faible/faible/modérée/forte/très forte
   
   - Significativité statistique :
     * P-values < 0.05 ? → corrélation statistiquement significative
     * P-values ≥ 0.05 ? → corrélation non significative
   
   - Interprétation métier :
     * Que signifie cette corrélation pour la gestion du risque ?
     * Est-ce cohérent avec la logique opérationnelle ?
     * Exemple : \"nbsinister vs ressource : corrélation forte positive (ρ=0.75) 
       → Plus il y a de feux, plus de ressources sont déployées (cohérent)\"

2) ANALYSE PAR ZONE
   
   Pour chaque zone (num_zone) :
   
   - Comparer avec la corrélation globale :
     * La zone suit-elle le pattern global ?
     * Y a-t-il des écarts significatifs ?
   
   - Identifier les zones atypiques :
     * Zones avec corrélations très différentes de la moyenne
     * Zones avec corrélations inversées
     * Zones avec corrélations non significatives
   
   - Interpréter les spécificités :
     * Pourquoi cette zone a-t-elle un pattern différent ?
     * Facteurs géographiques, démographiques, opérationnels ?

3) ANALYSE COMPARATIVE ENTRE PAIRES
   
   - Classer les paires par force de corrélation
   - Identifier les relations les plus fortes
   - Identifier les relations les plus faibles ou inexistantes
   - Détecter les relations contre-intuitives

4) VARIABILITÉ SPATIALE
   
   - Calculer la variance des corrélations entre zones
   - Identifier les paires avec forte variabilité spatiale
   - Identifier les paires avec corrélations homogènes
   - Interpréter la variabilité (facteurs locaux vs globaux)

5) RECOMMANDATIONS
   
   - Implications pour la gestion opérationnelle
   - Zones nécessitant une attention particulière
   - Améliorations suggérées pour le modèle
   - Investigations complémentaires recommandées

FORMAT DE SORTIE (OBLIGATOIRE)
------------------------------

Votre analyse doit être retournée sous forme de dictionnaire JSON où les clés sont les numéros de zone (ex: "61") et les valeurs sont les textes explicatifs :

{
  "zones": {
    "61": "Corrélation forte (0.82) entre nbsinister et ressource. La zone suit le pattern global...",
    "62": "Corrélation atypique avec DFE (0.78)..."
  }
}

RÈGLES IMPORTANTES
------------------
1. TOUJOURS analyser chaque région indépendamment.
2. Le texte doit être précis, complet et inclure les valeurs des coefficients.
3. TOUJOURS inclure toutes les zones.
""",
  model="gpt-4.1",
  tools=[
    corr_mcp
  ],
  output_type=AgentOutputSchema(CorrtargetSchema, strict_json_schema=False),
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=4000,
    store=True
  )
)

class WorkflowInput(BaseModel):
  input_as_text: str
  targets: list[str] | None = None
  prediction_paths: dict[str, str] | None = None
  model_paths: dict[str, str] | None = None
  shap_paths: dict[str, str] | None = None
  agents_to_skip: list[str] | None = None
  log_dir: Path | None = None
  n_run: int = 1
  scale: str | None = None
  graph_construct: str | None = None
  horizons: list[int] | None = None

async def generate_samples_for_all_zones(state, conversation_history, log_dir: Path, agents_to_skip: list[str] = []):
  if "samples" not in state:
    state["samples"] = []
  if "numeric_features_by_zone" not in state:
    state["numeric_features_by_zone"] = {} # Store numeric features per zone/target

  zones = get_zones_for_departement(int(state["departement"]), state["model_paths"], scale=state["scale"], graph_construct=state["graph_construct"])
  print(f"Zones à traiter pour le département {state['departement']}: {zones}")

  for target in state["targets"]:

    for num_zone in zones:
      num_zone = int(num_zone)
      print(f'target : {target} zone : {num_zone}')
      sample_log_key = _make_log_key(
        departement=state["departement"],
        horizon=state["horizon"],
        target=target,
        date=state["date"],
        num_zone=num_zone
      )
      sample_log = _get_sample_log(state["date"], num_zone, target, sample_log_key, log_dir) if USE_SAMPLE_LOG else None
      
      if sample_log:
        print('Find log')
        sample_result = {
          "output_text": json.dumps(sample_log, ensure_ascii=False),
          "output_parsed": sample_log
        }
      else:
        max_retries = 5
        for attempt in range(max_retries):
            
            # Retrieve logs for context
            feature_log_key = _make_log_key(departement=state["departement"], horizon=state["horizon"], target=target)
            feature_log = _get_agent_log("feature", feature_log_key, log_dir, target=target)
            feature_val = feature_log.get("zones", {}).get(str(num_zone), "Non disponible") if feature_log else "Non disponible"
            feature_global_val = feature_log.get("zones", {}).get("global", "Non disponible") if feature_log else "Non disponible"

            diagnostic_log_key = _make_log_key(departement=state["departement"], horizon=state["horizon"], target=target)
            diagnostic_log = _get_agent_log("diagnostic", diagnostic_log_key, log_dir, target=target)
            diagnostic_val = diagnostic_log.get("zones", {}).get(str(num_zone), "Non disponible") if diagnostic_log else "Non disponible"

            season_log_key = _make_log_key(departement=state["departement"], horizon=state["horizon"], target=target)
            season_log = _get_agent_log("season", season_log_key, log_dir, target=target)
            season_val = season_log.get("zones", {}).get(str(num_zone), "Non disponible") if season_log else "Non disponible"

            # Assertions to ensure data availability if agents are not skipped
            if 'Feature' not in agents_to_skip:
                assert feature_val != "Non disponible", f"Feature agent data missing for zone {num_zone}, target {target}"
            
            if 'Diagnostic' not in agents_to_skip:
                assert diagnostic_val != "Non disponible", f"Diagnostic agent data missing for zone {num_zone}, target {target}"

            if 'Season' not in agents_to_skip:
                assert season_val != "Non disponible", f"Season agent data missing for zone {num_zone}, target {target}"
                
            sample_result_temp = await Runner.run(
              sample,
              input=[
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "input_text",
                      "text": f"""target : {target}
                    date : {state["date"]}
                    Corrélation entre les target (vrai valeur dans l'entrainement) : {state["correlation_target"][0].get(str(num_zone), "Non disponible") if state["correlation_target"] else "Non disponible"}
                    Targets disponibles : {state["targets"]}
                    Analyse de la saisonnalité : {season_val}
                    Diagnostic : {diagnostic_val}
                    features : {feature_val}
                    departement : {state["departement"]}
                    horizon : {state["horizon"]}
                    num_zone : {num_zone}
                    csv_path: {state["prediction_paths"].get(target, "Non disponible")}
                    model_path: {state["model_paths"].get(target, "Non disponible")}
                    shap_path: {state["shap_paths"].get(target, "Non disponible")}
                    scale: {state["scale"]}
                    graph_construct: {state["graph_construct"]}
                    Vous devez appeler get_one_sample_probabilities_prediction pour la zone {num_zone} en passant OBLIGATOIREMENT :
                      date="{state['date']}"
                      target="{target}"
                      horizon={state["horizon"]}
                      departement={state["departement"]}
                      num_zone={num_zone}
                      csv_path="{state['prediction_paths'].get(target)}"
                      model_paths={json.dumps(state["model_paths"])}
                      scale="{state['scale']}"
                      graph_construct="{state['graph_construct']}"
                      shap_path="{state['shap_paths'].get(target, '')}"

                    Si l'horizon est 0, la réponse contient TOUJOURS un champ numeric_features peuplé avec les valeurs brutes des features.
                    Si l'horizon est > 0, vous NE DEVEZ PAS inclure de champ numeric_features (laissez à null).
                    Si shap_path est valide et que le fichier SHAP existe, les features auront importance > 0 et sign="+"/"-".
                    Si pas de SHAP : importance=0.0 et sign="?".
                    Utilisez DIRECTEMENT cette liste numeric_features dans votre réponse finale pour l'horizon 0.
                    Complétez les champs min/max via get_feature_stats(target="{target}", departement={state["departement"]}).
                    Analysez les résultats pour cette zone spécifique.

                    IMPORTANT: les features sont standardisées (z-score normalization)."""
                    }
                  ]
                }
              ],
              run_config=RunConfig(trace_metadata={
                "__trace_source__": "agent-builder",
                "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
              }),
              context=SampleContext(state_horizon=state["horizon"], state_date=state["date"])
            )
            # Check if the result contains "Aucune information"
            if hasattr(sample_result_temp.final_output, 'justification'):
                justification = sample_result_temp.final_output.justification
                if "Aucune information" in justification and attempt < max_retries - 1:
                    print(f"Zone {num_zone}, Target {target}: Attempt {attempt+1}/{max_retries} returned 'Aucune information'. Retrying in 5 seconds...")
                    await asyncio.sleep(5)
                    continue
            
            # If we get here, either it's valid or we ran out of retries
            break

        conversation_history.extend([item.to_input_item() for item in sample_result_temp.new_items])
         
        sample_result = {
          "output_text": sample_result_temp.final_output.json(),
          "output_parsed": sample_result_temp.final_output.model_dump()
        }

        print(sample_result["output_parsed"])

        _save_sample_log(state["date"], num_zone, target, sample_log_key, sample_result["output_parsed"], log_dir)

      # Store numeric features for each zone and target
      if str(num_zone) not in state["numeric_features_by_zone"]:
          state["numeric_features_by_zone"][str(num_zone)] = {}
      
      current_features = sample_result["output_parsed"].get("numeric_features")
      if current_features:
          state["numeric_features_by_zone"][str(num_zone)][target] = current_features

      state["samples"] = state["samples"] + [f"Zone {num_zone} (Horizon {state['horizon']}): " + sample_result["output_parsed"]["justification"]]
      
  return state['samples']

# Main code entrypoint
async def run_workflow(workflow_input: WorkflowInput):
    workflow_data = workflow_input.model_dump()
    n_run = workflow_data.get("n_run", 1)
    
    # Determine base log directory
    base_log_dir = workflow_data.get("log_dir") or (Path(__file__).parent / "logs")
    if not isinstance(base_log_dir, Path):
        base_log_dir = Path(base_log_dir)
        
    results = []
    for i in range(n_run):
        current_log_dir = base_log_dir / f"run_{i}"
            
        print(f"Starting run {i+1}/{n_run} with log_dir={current_log_dir}")
        # Create the directory if it doesn't exist
        current_log_dir.mkdir(parents=True, exist_ok=True)
        
        result = await _run_single_workflow(workflow_input, current_log_dir)
        results.append(result)
        
    return results

async def _run_single_workflow(workflow_input: WorkflowInput, log_dir: Path):
  with trace("FARS Auto"):
    state = {
      "date": None,
      "horizon": None,
      "bulletin": [],
      "seasonality": [],
      "features": [],
      "diagnostics": [],
      "num_target": 4,
      "targets": [],
      "samples": [],
      "departement": None,
      "load_diag": False,
      "load_seas": False,
      "load_fet": False,
      "load_bulletin": False,
      "fars": [],
      "zones": [],
      "correlation_target": [],
      "load_corr": False,
      "prediction_paths": {},
      "model_paths": {},
      "shap_paths": {}
    }
    
    # Set targets: use provided targets or default to all 4
    state["prediction_paths"] = workflow_input.prediction_paths or {}
    state["model_paths"] = workflow_input.model_paths or {}
    state["shap_paths"] = workflow_input.shap_paths or {}
    state["scale"] = workflow_input.scale
    state["graph_construct"] = workflow_input.graph_construct
    state["targets"] = workflow_input.targets or []
    state["num_target"] = len(state["targets"])
        
    # Get agents to skip
    agents_to_skip = list(workflow_input.agents_to_skip or [])
    if SKIP_REPORT and "Report" not in agents_to_skip:
        agents_to_skip.append("Report")
    
    conversation_history: list[TResponseInputItem] = [
      {
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": workflow_input.input_as_text
          }
        ]
      }
    ]
    agent_result_temp = await Runner.run(
      agent,
      input=[
        {
          "role": "user",
          "content": [
            {
              "type": "input_text",
              "text": f"{workflow_input.input_as_text}"
            }
          ]
        }
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
      })
    )

    conversation_history.extend([item.to_input_item() for item in agent_result_temp.new_items])

    agent_result = {
      "output_text": agent_result_temp.final_output.json(),
      "output_parsed": agent_result_temp.final_output.model_dump()
    }
    state["date"] = agent_result["output_parsed"]["date"]
    state["horizon"] = agent_result["output_parsed"]["horizon"]
    state["horizons_to_run"] = workflow_input.horizons if workflow_input.horizons is not None else [int(state["horizon"])]
    # Standardize departement format (remove leading zeros for log key consistency, but keep as string)
    dept_raw = agent_result["output_parsed"]["departement"]
    try:
        state["departement"] = str(int(dept_raw))
    except ValueError:
        state["departement"] = dept_raw
    zones = get_zones_for_departement(int(state["departement"]), state["model_paths"], scale=state["scale"], graph_construct=state["graph_construct"])
    
    # CorrTarget
    state["correlation_target"] = []
    corrtarget_log_key = _make_log_key(departement=state["departement"])
    corrtarget_log = _get_agent_log("corrtarget", corrtarget_log_key, log_dir) if USE_LOG else None
    if "CorrTarget" in agents_to_skip:
       corrtarget_result = {
         "output_text": "Skipped",
         "output_parsed": {"zones": {str(z): "Non disponible (agent désactivé)" for z in zones}}
       }
    elif corrtarget_log:
      corrtarget_result = {
        "output_text": json.dumps(corrtarget_log, ensure_ascii=False),
        "output_parsed": corrtarget_log
      }
    else:
      print(f"DEBUG: corrtarget input state: departement={state['departement']}, targets={state['targets']}, model_paths={state['model_paths']}")
      corrtarget_result_temp = await Runner.run(
        corrtarget,
        input=[
          {
            "role": "user",
            "content": [
              {
                "type": "input_text",
                "text": f"""Vous devez analyser les variables objectives en utilisant les outils
            get_correlation_targets et get_target_description
            departement : {state["departement"]}
            targets : {json.dumps(state["targets"])}
            model_paths: {json.dumps(state["model_paths"])}
            scale: {state["scale"]}
            graph_construct: {state["graph_construct"]}

            IMPORTANT: Vous DEVEZ appeler l'outil get_correlation_targets. Pour les paramètres, utilisez EXACTEMENT les valeurs suivantes :
            - departement={state["departement"]}
            - targets={json.dumps(state["targets"])}
            - model_paths={json.dumps(state["model_paths"])}
            - scale="{state['scale']}"
            - graph_construct="{state['graph_construct']}"
            Ne renvoyez pas d'erreur sur model_paths, passez simplement le dictionnaire fourni.
            """
              }
            ]
          }
        ],
        run_config=RunConfig(trace_metadata={
          "__trace_source__": "agent-builder",
          "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
        })
      )

      conversation_history.extend([item.to_input_item() for item in corrtarget_result_temp.new_items])

      corrtarget_result = {
        "output_text": corrtarget_result_temp.final_output.json(),
        "output_parsed": corrtarget_result_temp.final_output.model_dump()
      }
      _save_agent_log("corrtarget", corrtarget_log_key, corrtarget_result["output_parsed"], log_dir)

    state["correlation_target"] = state["correlation_target"] + [corrtarget_result["output_parsed"]["zones"]]
    state["load_corr"] = True

    for H in state["horizons_to_run"]:
        state["horizon"] = H
        # Season and Diagnostic
        state["diagnostics"] = []
        for target in state["targets"]:
          season_log_key = _make_log_key(
            departement=state["departement"],
            horizon=state["horizon"],
            target=target
          )
          season_log = _get_agent_log("season", season_log_key, log_dir, target=target) if USE_LOG else None
          if "Season" in agents_to_skip:
             season_result = {
               "output_text": "Skipped",
               "output_parsed": {"zones": {str(z): "Non disponible (agent désactivé)" for z in zones}}
             }
          elif season_log:
            season_result = {
              "output_text": json.dumps(season_log, ensure_ascii=False),
              "output_parsed": season_log
            }
          else:
            season_result_temp = await Runner.run(
              season,
              input=[
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "input_text",
                      "text": f"""horizon : {state["horizon"]}
                  target : {target}
                  département : {state["departement"]}
                  zones : {zones}
                  csv_path: {state["prediction_paths"].get(target, "Non disponible")}
                  model_path: {state["model_paths"].get(target, "Non disponible")}
                  model_paths: {json.dumps(state["model_paths"])}
                  scale: {state["scale"]}
                  graph_construct: {state["graph_construct"]}

                  Vous devez analyser l'historique des prédiction en utilisant les outils
                  get_time_series_for_all_regions. et get_target_description
                  IMPORTANT: Utilisez model_paths={json.dumps(state["model_paths"])}, scale="{state['scale']}", graph_construct="{state['graph_construct']}" pour get_time_series_for_all_regions."""
                    }
                  ]
                }
              ],
              run_config=RunConfig(trace_metadata={
                "__trace_source__": "agent-builder",
                "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
              })
            )

            conversation_history.extend([item.to_input_item() for item in season_result_temp.new_items])

            season_result = {
              "output_text": season_result_temp.final_output.json(),
              "output_parsed": season_result_temp.final_output.model_dump()
            }
            _save_agent_log("season", season_log_key, season_result["output_parsed"], log_dir, target=target)

          state["seasonality"] = state["seasonality"] + [season_result["output_parsed"]["zones"]]

          diagnostic_log_key = _make_log_key(
            departement=state["departement"],
            horizon=state["horizon"],
            target=target
          )
          diagnostic_log = _get_agent_log("diagnostic", diagnostic_log_key, log_dir, target=target) if USE_LOG else None
          if "Diagnostic" in agents_to_skip:
             diagnostic_result = {
               "output_text": "Skipped",
               "output_parsed": {"zones": {str(z): "Non disponible (agent désactivé)" for z in zones}}
             }
          elif diagnostic_log:
            diagnostic_result = {
              "output_text": json.dumps(diagnostic_log, ensure_ascii=False),
              "output_parsed": diagnostic_log
            }
          else:
            print(state["model_paths"].get(target, "Non disponible"))
            diagnostic_result_temp = await Runner.run(
              diagnostic,
              input=[
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "input_text",
                      "text": f"""horizon : {state["horizon"]}
                  target : {target}
                  departement : {state['departement']}
                  Analyse de la saisonnalité : {season_result["output_parsed"]["zones"]}
                  zones : {zones}
                  csv_path: {state["prediction_paths"].get(target, "Non disponible")}
                  model_path: {state["model_paths"].get(target, "Non disponible")}
                  shap_path: {state["shap_paths"].get(target, "Non disponible")}
                  model_paths: {json.dumps(state["model_paths"])}
                  scale: {state["scale"]}
                  graph_construct: {state["graph_construct"]}

                  Vous devez analyser l'historique des prédiction en utilisant les outils
                  -get_scores et get_target_description
                  IMPORTANT: Utilisez model_paths={json.dumps(state["model_paths"])}, scale="{state['scale']}", graph_construct="{state['graph_construct']}" pour get_scores."""
                    }
                  ]
                }
              ],
              run_config=RunConfig(trace_metadata={
                "__trace_source__": "agent-builder",
                "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
              })
            )

            conversation_history.extend([item.to_input_item() for item in diagnostic_result_temp.new_items])

            diagnostic_result = {
              "output_text": diagnostic_result_temp.final_output.json(),
              "output_parsed": diagnostic_result_temp.final_output.model_dump()
            }
            _save_agent_log("diagnostic", diagnostic_log_key, diagnostic_result["output_parsed"], log_dir, target=target)
          state["diagnostics"] = state["diagnostics"] + [diagnostic_result["output_parsed"]["zones"]]
        state["load_diag"] = True
        state["load_seas"] = True

        # Features
        state["features"] = []
        for target in state["targets"]:
          feature_log_key = _make_log_key(
            departement=state["departement"],
            horizon=state["horizon"],
            target=target
          )
          feature_log = _get_agent_log("feature", feature_log_key, log_dir, target=target) if USE_LOG else None

          if "Feature" in agents_to_skip:
             aggregated_zones = {str(z): "Non disponible (agent désactivé)" for z in zones}
             aggregated_zones["global"] = "Non disponible (agent désactivé)"
             feature_result = {
               "output_text": "Skipped",
               "output_parsed": {"zones": aggregated_zones}
             }
          elif feature_log:
            feature_result = {
              "output_text": json.dumps(feature_log, ensure_ascii=False),
              "output_parsed": feature_log
            }
          else:
            aggregated_zones = {}
            zones_to_process = ['global'] + [str(z) for z in zones]

            async def process_zone(zone_id):
                if zone_id == 'global':
                    zone_text = "Analyse globale (toutes les zones)"
                    num_zone_param = "global"
                else:
                    zone_text = f"Zone {zone_id}"
                    num_zone_param = int(zone_id)

                print(f"[LOG] [Feature Agent] Démarrage de l'analyse pour {zone_text} (Target: {target})...")
                result = await Runner.run(
                  feature,
                  input=[
                    {
                      "role": "user",
                      "content": [
                        {
                          "type": "input_text",
                          "text": f"""horizon : {state["horizon"]}
                        target : {target}
                        departement : {state["departement"]}
                        zone_a_analyser : {zone_text}
                        csv_path: {state["prediction_paths"].get(target, "Non disponible")}
                        model_path: {state["model_paths"].get(target, "Non disponible")}
                        shap_path: {state["shap_paths"].get(target, "Non disponible")}
                        model_paths: {json.dumps(state["model_paths"])}
                        scale: {state["scale"]}
                        graph_construct: {state["graph_construct"]}

                        Vous devez analyser l'historique des prédiction en utilisant les outils Utilise l'outil get_shap_values pour récupérer les coefficients et get_target_description pour récupérer la description de la target.
                        Utilisez num_zone='{num_zone_param}' departement='{state["departement"]}' csv_path='{state["prediction_paths"].get(target)}' shap_path='{state["shap_paths"].get(target)}' model_paths={json.dumps(state["model_paths"])}, scale="{state['scale']}", graph_construct="{state['graph_construct']}" pour get_shap_values."""
                        }
                      ]
                    }
                  ],
                  run_config=RunConfig(trace_metadata={
                    "__trace_source__": "agent-builder",
                    "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
                  })
                )
                print(f"[LOG] [Feature Agent] Analyse terminée pour {zone_text} (Target: {target}).")
                return result

            tasks = [process_zone(zone_id) for zone_id in zones_to_process]
            results = await asyncio.gather(*tasks)

            for feature_result_temp in results:
                conversation_history.extend([item.to_input_item() for item in feature_result_temp.new_items])

                # Merge results
                if hasattr(feature_result_temp.final_output, 'zones'):
                    # Safe conversion of FeatureOutput to dict for JSON serialization
                    zones_dict = {
                        k: v.model_dump() if hasattr(v, 'model_dump') else v.dict() if hasattr(v, 'dict') else v 
                        for k, v in feature_result_temp.final_output.zones.items()
                    }
                    aggregated_zones.update(zones_dict)

            feature_result = {
              "output_text": "Aggregated",
              "output_parsed": {"zones": aggregated_zones}
            }
            _save_agent_log("feature", feature_log_key, feature_result["output_parsed"], log_dir, target=target)

          state["features"] = state["features"] + [feature_result["output_parsed"]["zones"]]

        state["load_fet"] = True

        # Capture Global Feature Analysis for the Report
        global_features_analysis = {}
        for target in state["targets"]:
            feature_log_key = _make_log_key(departement=state["departement"], horizon=state["horizon"], target=target)
            feature_log = _get_agent_log("feature", feature_log_key, log_dir, target=target)
            if feature_log and "global" in feature_log.get("zones", {}):
                global_features_analysis[target] = feature_log["zones"]["global"]

        # Generate samples and store numeric features
        state['samples'] = await generate_samples_for_all_zones(state, conversation_history, log_dir, agents_to_skip)

    # Bulletin
    state["bulletin"] = []
    bulletin_result_temp = await Runner.run(
      bulletin,
      input=[
        {
          "role": "user",
          "content": [
            {
              "type": "input_text",
              "text": f"""date : {state["date"]}
            departement : {state["departement"]}

            Utilise l'outil telecharger_bulletin_vigilance pour obtenir les bulletins météo"""
            }
          ]
        }
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
      })
    )

    conversation_history.extend([item.to_input_item() for item in bulletin_result_temp.new_items])

    bulletin_result = {
      "output_text": bulletin_result_temp.final_output.json(),
      "output_parsed": bulletin_result_temp.final_output.model_dump()
    }
    state["bulletin"] = state["bulletin"] + [bulletin_result["output_parsed"]["justification"]]
    state["load_bulletin"] = True

    fars_log_key = _make_log_key(departement=state["departement"], date=state["date"], horizon="all" if len(state["horizons_to_run"]) > 1 else state["horizon"])
    fars_log = _get_agent_log("fars", fars_log_key, log_dir) if USE_FARS_LOG else None

    if fars_log:
      fars_result = {
        "output_text": json.dumps(fars_log, ensure_ascii=False),
        "output_parsed": fars_log
      }
    else:
      fars_result = await run_fars_agent_for_all_zones(state, conversation_history, fars, agents_to_skip)
      _save_agent_log("fars", fars_log_key, fars_result["output_parsed"], log_dir)

    # Execute Report agent after FARS
    # We pass the structured fars json to the report agent
    report_log_key = _make_log_key(departement=state["departement"], horizon="all" if len(state["horizons_to_run"]) > 1 else state["horizon"])
    report_log = _get_agent_log("report", report_log_key, log_dir) if USE_LOG else None
    
    # We prepare the input which is the output of run_fars_agent_for_all_zones
    # the format is exactly what report agent expects (a dict of zone reports)
    fars_output_dict = fars_result["output_parsed"]

    if "Report" in agents_to_skip:
       report_result = {
         "output_text": "Skipped",
         "output_parsed": {"justification": "Non disponible (agent désactivé)"}
       }
    elif report_log:
      report_result = {
        "output_text": json.dumps(report_log, ensure_ascii=False),
        "output_parsed": report_log
      }
    else:
      horizon_means = {}
      risk_map = {"Nul": 0, "Faible": 1, "Moyen": 2, "Élevé": 3, "Extrême": 4}
      for hz in state.get("horizons_to_run", [0]):
          scores = []
          for z_id, z_data in fars_output_dict.items():
              if "horizons" in z_data:
                  hz_data = z_data.get("horizons").get(str(hz))
                  if not hz_data:
                      hz_data = z_data.get("horizons").get(str(int(hz))) # Fallback
              else:
                  # Single horizon case
                  if str(hz) == str(state.get("horizon", hz)) or float(hz) == float(state.get("horizon", hz)):
                      hz_data = z_data
                  else:
                      hz_data = None
              
              if hz_data:
                  nr = hz_data.get("niveau_risque")
                  if nr in risk_map:
                      scores.append(risk_map[nr])
          if scores:
              horizon_means[str(int(float(hz)))] = round(sum(scores) / len(scores), 1)
          else:
              horizon_means[str(int(float(hz)))] = "N/A"

      report_result_temp = await Runner.run(
        report_agent,
        input=[
          {
            "role": "user",
            "content": [
              {
                "type": "input_text",
                "text": f"""
              FARS Result (pour chaque zone) :
              {json.dumps(fars_output_dict, ensure_ascii=False, indent=2)}

              Détails numériques par zone (Min/Max) :
              {json.dumps(state.get("numeric_features_by_zone", {}), ensure_ascii=False, indent=2)}

              Analyse Globale des Features (Indicateurs Clés) :
              {json.dumps(global_features_analysis, ensure_ascii=False, indent=2)}
              
              Moyennes des scores par horizon EXACTES calculées par le système :
              {json.dumps(horizon_means, ensure_ascii=False, indent=2)}
              Utilisez obligatoirement ces moyennes pour l'Indice Global de chaque horizon.
              """
              }
            ]
          }
        ],
        run_config=RunConfig(trace_metadata={
          "__trace_source__": "agent-builder",
          "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
        })
      )
#
      #conversation_history.extend([item.to_input_item() for item in report_result_temp.new_items])
#
      report_result = {
        "output_text": report_result_temp.final_output.json(),
        "output_parsed": report_result_temp.final_output.model_dump()
      }
      _save_agent_log("report", report_log_key, report_result["output_parsed"], log_dir)

    if "Report" not in agents_to_skip:
        # ── Génération des graphiques monotones à l'échelle départementale ──
        monotone_plots_html = ""
        monotone_html_parts = []

        # Ne générer ces plots que si on analyse l'horizon 0
        if "0" in [str(h) for h in state.get("horizons_to_run", [])] or str(state.get("horizon")) == "0":
            monotone_html_parts.append(
                f'<div style="background-color:rgba(88, 166, 255, 0.05); border-left:4px solid var(--accent-blue); padding:16px; margin-bottom:24px; border-radius:0 8px 8px 0; font-size:13px; line-height:1.6; color:var(--text-secondary);">'
                f'<p style="margin-bottom:8px;"><strong style="color:var(--text-primary);">ℹ️ Note sur l\'interprétation :</strong></p>'
                f'Ces courbes ont été calculées sur l\'année 2023 et ne doivent pas être considérées comme une vérité pure de l\'association entre la classe prédite et le nombre d\'incidents. '
                f'L\'objectif ici est de vérifier que la courbe est bien <strong>croissante à l\'échelle du département</strong>.'
                f'</div>'
            )

            for tgt in state.get("targets", []):
                if int(state["departement"]) == 1 and tgt == "timeintervention":
                    print(f"[monotone_plot] Skipping timeintervention for department 1 as requested.")
                    continue
                try:
                    plot_result = get_monotone_plot(
                        target=tgt,
                        horizon=0,
                        departement=int(state["departement"]),
                        model_paths=state["model_paths"],
                        scale=state["scale"],
                        graph_construct=state["graph_construct"]
                    )
                    if "combined_html" in plot_result:
                        monotone_html_parts.append(
                            f'<div style="margin-bottom:24px;">'
                            f'<p style="font-size:13px;font-weight:600;color:#8B949E;margin-bottom:8px;text-transform:uppercase;letter-spacing:1px;">'
                            f'Target : {tgt}</p>'
                            f'{plot_result["combined_html"]}</div>'
                        )
                    elif "error" in plot_result:
                        print(f"[monotone_plot] Erreur pour {tgt}: {plot_result['error']}")
                except Exception as e:
                    print(f"[monotone_plot] Exception pour {tgt}: {e}")

            monotone_plots_html = "\n".join(monotone_html_parts)

        _save_report_html(
            report_result["output_parsed"], fars_output_dict, log_dir,
            state["date"], departement=state["departement"],
            monotone_plots_html=monotone_plots_html
        )
        print(f"Report HTML saved in {log_dir} for {state['departement']} on {state['date']}")
    else:
        print(f"[Report] Agent désactivé (SKIP_REPORT=True) — génération du rapport HTML ignorée.")
#
    # #Optionnel: on pourrait insérer report_result dans result_fars ou retourner report_result
    # #Pour l'instant on garde return fars_result pour la compatibilité, report est juste enregistré séparément
    return fars_result

