#!/usr/bin/env python3
"""
Script principal pour exécuter la pipeline FARS (Fire Analysis and Risk System).
Ce script génère des bulletins de risque d'incendie pour une plage de dates donnée.
"""

import asyncio
import json
import csv
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from fars_local_v2 import run_workflow, WorkflowInput

# ============================================================================
# CONFIGURATION PAR DÉFAUT
# ============================================================================

# Dates de début et de fin
DEFAULT_START_DATE = "2023-08-25"  # Format: YYYY-MM-DD
DEFAULT_STOP_DATE = "2023-08-31"   # Format: YYYY-MM-DD

# Département à analyser
DEFAULT_DEPARTEMENT = 6  # Alpes-Maritimes

# Horizon de prédiction (en jours)
DEFAULT_HORIZON = 0

# Répertoire de sortie pour les bulletins
DEFAULT_OUTPUT_DIR = "Bulletin"

# Targets par défaut
DEFAULT_TARGETS = ["DFE", "nbsinister", "timeintervention", "ressource"]

# Nombre maximum de tentatives en cas d'erreur
MAX_RETRIES = 20

# Délai initial entre les tentatives (en secondes)
RETRY_DELAY = 5

# ============================================================================
# ENCODAGE DES NIVEAUX DE RISQUE ET D'INCERTITUDE
# ============================================================================

RISK_LEVEL_ENCODING = {
    "Nul": 0,
    "Faible": 1,
    "Moyen": 2,
    "Élevé": 3,
    "Elevé": 3,  # Variante sans accent
    "Extrême": 4,
    "Extreme": 4  # Variante sans accent
}

def encode_risk_level(level: str) -> int:
    """Encode le niveau de risque en valeur numérique 0-4."""
    return RISK_LEVEL_ENCODING.get(level, 2)  # Par défaut: Moyen (2)


def encode_uncertainty(uncertainty_value: float) -> int:
    """
    Encode l'incertitude en valeur 0-4.
    
    Règle d'encodage:
    - 0-0.2: 0 (très faible)
    - 0.2-0.4: 1 (faible)
    - 0.4-0.6: 2 (moyenne)
    - 0.6-0.8: 3 (élevée)
    - 0.8-1.0: 4 (très élevée)
    """
    if uncertainty_value < 0.2:
        return 0
    elif uncertainty_value < 0.4:
        return 1
    elif uncertainty_value < 0.6:
        return 2
    elif uncertainty_value < 0.8:
        return 3
    else:
        return 4


# ============================================================================
# FONCTIONS PRINCIPALES
# ============================================================================

def generate_date_range(start_date: str, stop_date: str):
    """Génère une liste de dates entre start_date et stop_date (inclus)."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    stop = datetime.strptime(stop_date, "%Y-%m-%d")
    
    current = start
    while current <= stop:
        yield current.strftime("%Y-%m-%d")
        current += timedelta(days=1)

async def run_fars_for_date(date: str, horizon: int, departement: str, output_dir: Path, targets: list = None, agents_to_skip: list = None, n_run: int = 1, read_only: bool = False):
    """
    Exécute la pipeline FARS pour une date donnée.
    
    Args:
        date: Date de prédiction
        horizon: Horizon de prédiction (en jours)
        departement: Numéro du département
        output_dir: Répertoire de sortie pour les bulletins et logs
        targets: Liste des targets à utiliser (optionnel)
        agents_to_skip: Liste des agents à ignorer (optionnel)
        n_run: Nombre de runs à exécuter
        read_only: Si True, ne lance pas le workflow mais lit les bulletins existants
    
    Returns:
        list: Liste des résultats de l'agent FARS (un par run)
    """
    print(f"\n{'='*80}")
    print(f"Traitement de la date: {date}")
    print(f"Horizon: {horizon} jours")
    print(f"Département: {departement}")
    if targets:
        print(f"Targets: {', '.join(targets)}")
    if agents_to_skip:
        print(f"Agents ignorés: {', '.join(agents_to_skip)}")
    print(f"Nombre de runs: {n_run}")
    if read_only:
        print("MODE LECTURE SEULE: Chargement des bulletins existants")
    print(f"{'='*80}\n")
    
    if read_only:
        # Mode lecture seule: on charge les bulletins existants
        parsed_results = []
        for i in range(n_run):
            # Construit le chemin attendu: output_dir / run_{i} / bulletin_{date}.json
            run_dir = output_dir / f"run_{i}"
            bulletin_file = run_dir / f"bulletin_{date}.json"
            
            if bulletin_file.exists():
                try:
                    with open(bulletin_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # On reconstruit la structure attendue par le reste du script
                    # Si le fichier contient déjà 'output_parsed', on l'utilise, sinon on suppose que c'est le contenu parsé
                    output_parsed = data.get('output_parsed', data)
                    
                    result = {
                        'output_parsed': output_parsed,
                        'run_id': i,
                        'targets_used': data.get('metadata', {}).get('targets_used', targets),
                        'agents_status': data.get('metadata', {}).get('agents_status', {})
                    }
                    parsed_results.append(result)
                    print(f"✅ Bulletin chargé pour run {i}: {bulletin_file}")
                except Exception as e:
                    print(f"⚠️ Erreur lors du chargement du bulletin {bulletin_file}: {e}")
            else:
                print(f"⚠️ Bulletin introuvable pour run {i}: {bulletin_file}")
        
        return parsed_results
    
    # Créer l'input pour le workflow
    workflow_input = WorkflowInput(
        input_as_text=f"Date: {date}, Horizon: {horizon}, Département: {departement}",
        targets=targets,
        agents_to_skip=agents_to_skip,
        log_dir=output_dir / "logs",
        n_run=n_run
    )
    
    # Exécuter le workflow
    try:
        results = await run_workflow(workflow_input)
        
        # Ensure results is a list
        if not isinstance(results, list):
            results = [results]
            
        parsed_results = []
        
        for i, result in enumerate(results):
            # Parser le JSON imbriqué dans output_text
            if result and 'output_text' in result:
                try:
                    # Nettoyer la chaîne si nécessaire (parfois le modèle ajoute du markdown ```json ... ```)
                    json_str = result['output_text']
                    if "```json" in json_str:
                        json_str = json_str.split("```json")[1].split("```")[0].strip()
                    elif "```" in json_str:
                        json_str = json_str.split("```")[1].split("```")[0].strip()
                    
                    # Transform to list format {"output": [...]}
                    parsed_dict = json.loads(json_str)
                    output_list = []
                    
                    for zone_id, data in parsed_dict.items():
                        if isinstance(data, dict):
                            # Inject num_zone and horizon
                            try:
                                data['num_zone'] = int(zone_id)
                            except ValueError:
                                data['num_zone'] = zone_id
                                
                            data['horizon'] = horizon
                            output_list.append(data)
                    
                    result['output_parsed'] = {"output": output_list}
                    result['run_id'] = i
                    parsed_results.append(result)
                    
                except json.JSONDecodeError as e:
                    print(f"⚠️ Erreur de parsing JSON pour {date} (Run {i+1}): {e}")
                    # Fallback
                    result['output_parsed'] = {"output": []}
                    result['run_id'] = i
                    parsed_results.append(result)
            elif result:
                 result['run_id'] = i
                 parsed_results.append(result)
        
        return parsed_results
    except Exception as e:
        print(f"❌ Erreur lors du traitement de {date}: {e}")
        return []


def save_bulletin_json(date: str, result: dict, output_dir: Path):
    """Sauvegarde le bulletin au format JSON."""
    output_file = output_dir / f"bulletin_{date}.json"
    
    # On sauvegarde la version parsée si elle existe, sinon le résultat brut
    data_to_save = result.get('output_parsed', result)
    
    # Ajouter les métadonnées de configuration
    if 'targets_used' in result:
        data_to_save['metadata'] = {
            'targets_used': result['targets_used'],
            'agents_status': result.get('agents_status', {})
        }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Bulletin JSON sauvegardé: {output_file}")


def save_bulletin_txt(date: str, result: dict, output_dir: Path):
    """Sauvegarde le bulletin au format texte lisible."""
    output_file = output_dir / f"bulletin_{date}.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"BULLETIN DE RISQUE D'INCENDIE - {date}\n")
        f.write("=" * 80 + "\n\n")
        
        # Extraire les données du résultat
        if 'output_parsed' in result and isinstance(result['output_parsed'], dict):
            data = result['output_parsed']
            
            # Check for "output" key which contains the list
            items = data.get('output', [])
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                        
                    zone_id = item.get('num_zone', 'N/A')
                    f.write(f"Zone: {zone_id}\n")
                    f.write(f"Type de risque: {item.get('type_risque', 'N/A')}\n")
                    f.write(f"Niveau de risque: {item.get('niveau_risque', 'N/A')}\n")
                    
                    # Situation
                    situation = item.get('Texte_situation_actuelle', 'N/A')
                    f.write(f"\nSituation actuelle:\n{situation}\n")
                    
                    # Qualification
                    qualification = item.get('Texte_qualification', 'N/A')
                    f.write(f"\nQualification:\n{qualification}\n")
                    
                    # Recommandation
                    recommendation = item.get('recommendation', 'N/A')
                    f.write(f"\nRecommandation:\n{recommendation}\n")
                    
                    # Incertitude
                    incertitude = item.get('incertitude', 'N/A')
                    f.write(f"\nIncertitude: {incertitude}\n")
                    
                    # Explication incertitude
                    incertitude_expl = item.get('incertitude_explication', 'N/A')
                    f.write(f"Explication de l'incertitude:\n{incertitude_expl}\n")
                    
                    f.write("\n" + "=" * 80 + "\n\n")
    
    print(f"✅ Bulletin TXT sauvegardé: {output_file}")


def extract_risk_scores(date: str, result: dict):
    """
    Extrait les scores de risque et d'incertitude du résultat FARS.
    
    Returns:
        list: Liste de dictionnaires avec les scores par zone
    """
    scores = []
    
    if result and 'output_parsed' in result and isinstance(result['output_parsed'], dict):
        data = result['output_parsed']
        
        # Check for "output" key which contains the list
        items = data.get('output', [])
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                
                zone_id = item.get('num_zone', '')
                
                # Extraire le niveau de risque
                risk_level = item.get('niveau_risque', 'Moyen')
                risk_score = encode_risk_level(risk_level)
                
                # Extraire l'incertitude
                uncertainty_val_raw = item.get('incertitude', 0.5)
                
                # Gérer différents formats d'incertitude (float 0.32 ou str "32%")
                try:
                    if isinstance(uncertainty_val_raw, str) and '%' in uncertainty_val_raw:
                        uncertainty_value = float(uncertainty_val_raw.rstrip('%')) / 100.0
                    else:
                        uncertainty_value = float(uncertainty_val_raw)
                except (ValueError, TypeError):
                    uncertainty_value = 0.5
                
                uncertainty_pct = f"{int(uncertainty_value * 100)}%"
                uncertainty_score = encode_uncertainty(uncertainty_value)
                
                uncertainty_score = encode_uncertainty(uncertainty_value)
                
                score_entry = {
                    'date': date,
                    'num_zone': zone_id,
                    'risk_level': risk_level,
                    'risk_score': risk_score,
                    'uncertainty_pct': uncertainty_pct,
                    'uncertainty_value': uncertainty_value,
                    'uncertainty_score': uncertainty_score,
                    'run': result.get('run_id', 0)
                }

                # Extract model influence weights
                for key, value in item.items():
                    if key.startswith('model_influence_'):
                        score_entry[key] = value
                
                scores.append(score_entry)
    
    return scores


def save_risk_scores_csv(all_scores: list, csv_output: Path):
    """Sauvegarde tous les scores de risque dans un fichier CSV."""
    if not all_scores:
        print("⚠️  Aucun score à sauvegarder")
        return
    
    fieldnames = ['date', 'num_zone', 'risk_level', 'risk_score', 
                  'uncertainty_pct', 'uncertainty_value', 'uncertainty_score', 'run',
                  'model_influence_DFE', 'model_influence_nbsinister',
                  'model_influence_timeintervention', 'model_influence_ressource']
    
    with open(csv_output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_scores)
    
    print(f"\n✅ Scores de risque sauvegardés: {csv_output}")
    print(f"   Total d'entrées: {len(all_scores)}")


# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def load_config(config_path: str) -> dict:
    """Charge la configuration depuis un fichier JSON."""
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    return config


def parse_arguments():
    """Parse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Pipeline FARS - Fire Analysis and Risk System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--config",
        help="Chemin vers le fichier de configuration JSON"
    )
    group.add_argument(
        "--config-dir",
        help="Chemin vers un dossier contenant plusieurs fichiers de configuration JSON"
    )
    
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Si activé, ne lance pas le workflow mais lit les bulletins existants pour générer le CSV"
    )
    
    return parser.parse_args()

async def run_single_config(config_path: str, read_only: bool = False):
    """Exécute la pipeline FARS pour un fichier de configuration unique."""
    # Charger la configuration depuis le fichier JSON
    config = load_config(config_path)
    
    # Extraire les paramètres de configuration
    START_DATE = config.get("start_date", DEFAULT_START_DATE)
    STOP_DATE = config.get("stop_date", DEFAULT_STOP_DATE)
    DEPARTEMENT = config.get("departement", DEFAULT_DEPARTEMENT)
    HORIZON = config.get("horizon", DEFAULT_HORIZON)
    TARGETS = config.get("targets")  # None si non spécifié
    AGENTS_TO_SKIP = config.get("agents_to_skip", [])
    N_RUN = config.get("n_run", 1)
    
    # Répertoire de sortie
    OUTPUT_DIR = Path(config.get("BASE_DIR", './')) / Path('FARS_ARTICLE') / Path(config.get("output_dir", DEFAULT_OUTPUT_DIR))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_OUTPUT = OUTPUT_DIR / "risk_scores.csv"
    
    print("\n" + "=" * 80)
    print("PIPELINE FARS - Fire Analysis and Risk System")
    print("=" * 80)
    print(f"\nConfiguration: {config_path}")
    print(f"  Date de début: {START_DATE}")
    print(f"  Date de fin: {STOP_DATE}")
    print(f"  Département: {DEPARTEMENT}")
    print(f"  Horizon: {HORIZON} jours")
    if TARGETS:
        print(f"  Targets: {', '.join(TARGETS)}")
    else:
        print(f"  Targets: Toutes ({', '.join(DEFAULT_TARGETS)})")
    if AGENTS_TO_SKIP:
        print(f"  Agents ignorés: {', '.join(AGENTS_TO_SKIP)}")
    print(f"  Nombre de runs: {N_RUN}")
    print(f"  Répertoire de sortie: {OUTPUT_DIR}")
    if read_only:
        print("  MODE: Lecture seule (pas d'inférence)")
    print("\n" + "=" * 80 + "\n")
    
    # Liste pour stocker tous les scores
    all_scores = []
    
    # Générer la liste des dates
    dates = list(generate_date_range(START_DATE, STOP_DATE))
    print(f"📅 Traitement de {len(dates)} date(s)\n")
    
    # Traiter chaque date
    for i, date in enumerate(dates, 1):
        print(f"\n[{i}/{len(dates)}] Traitement en cours...")
        
        # Système de retry avec backoff exponentiel
        results = []
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # Exécuter FARS pour cette date
                results = await run_fars_for_date(date, HORIZON, DEPARTEMENT, OUTPUT_DIR, TARGETS, AGENTS_TO_SKIP, N_RUN, read_only=read_only)
                
                if results:
                    # Succès - sortir de la boucle de retry
                    break
                else:
                    # Résultat vide mais pas d'exception
                    if attempt < MAX_RETRIES:
                        delay = RETRY_DELAY * (2 ** (attempt - 1))  # Backoff exponentiel
                        print(f"⚠️  Tentative {attempt}/{MAX_RETRIES} échouée pour {date}")
                        print(f"   Nouvelle tentative dans {delay} secondes...")
                        await asyncio.sleep(delay)
                    else:
                        print(f"❌ Échec définitif après {MAX_RETRIES} tentatives pour {date}")
                        
            except Exception as e:
                if attempt < MAX_RETRIES:
                    delay = RETRY_DELAY * (2 ** (attempt - 1))  # Backoff exponentiel
                    print(f"⚠️  Erreur lors de la tentative {attempt}/{MAX_RETRIES} pour {date}: {e}")
                    print(f"   Nouvelle tentative dans {delay} secondes...")
                    await asyncio.sleep(delay)
                else:
                    print(f"❌ Échec définitif après {MAX_RETRIES} tentatives pour {date}: {e}")
                    results = []
        
        # Traiter les résultats finaux
        if results:
            for result in results:
                run_id = result.get('run_id', 0)
                
                # Determine output directory for this run
                run_output_dir = OUTPUT_DIR / f"run_{run_id}"
                
                run_output_dir.mkdir(parents=True, exist_ok=True)
                
                # Sauvegarder les bulletins
                save_bulletin_json(date, result, run_output_dir)
                save_bulletin_txt(date, result, run_output_dir)
                
                # Extraire et stocker les scores
                scores = extract_risk_scores(date, result)
                all_scores.extend(scores)
            
            print(f"✅ Date {date} traitée avec succès ({len(results)} runs)")
        else:
            print(f"❌ Échec du traitement pour {date}")
            # En mode read-only, on ne veut peut-être pas quitter brutalement si un fichier manque
            if not read_only:
                exit(1)
    
    # Sauvegarder tous les scores dans le CSV
    save_risk_scores_csv(all_scores, CSV_OUTPUT)
    
    print("\n" + "=" * 80)
    print("✅ PIPELINE TERMINÉE")
    print("=" * 80 + "\n")
    
    return len(all_scores) > 0  # Retourne True si au moins un score a été généré


async def run_all_configs(config_dir: str, read_only: bool = False):
    """Exécute la pipeline FARS pour tous les fichiers de configuration dans un dossier."""
    config_path = Path(config_dir)
    
    if not config_path.exists():
        print(f"❌ Erreur: Le dossier {config_dir} n'existe pas")
        return
    
    if not config_path.is_dir():
        print(f"❌ Erreur: {config_dir} n'est pas un dossier")
        return
    
    # Trouver tous les fichiers JSON dans le dossier
    config_files = sorted(config_path.glob("*.json"))
    
    if not config_files:
        print(f"⚠️  Aucun fichier de configuration JSON trouvé dans {config_dir}")
        return
    
    print("\n" + "=" * 80)
    print("EXÉCUTION BATCH - FARS")
    print("=" * 80)
    print(f"\nDossier de configuration: {config_dir}")
    print(f"Nombre de configurations trouvées: {len(config_files)}")
    print("\nFichiers à traiter:")
    for i, config_file in enumerate(config_files, 1):
        print(f"  {i}. {config_file.name}")
    print("\n" + "=" * 80 + "\n")
    
    # Statistiques
    success_count = 0
    failure_count = 0
    
    # Traiter chaque configuration
    for i, config_file in enumerate(config_files, 1):
        print(f"\n{'#' * 80}")
        print(f"# CONFIGURATION {i}/{len(config_files)}: {config_file.name}")
        print(f"{'#' * 80}\n")
        
        try:
            success = await run_single_config(str(config_file), read_only=read_only)
            if success:
                success_count += 1
            else:
                failure_count += 1
        except Exception as e:
            print(f"\n❌ Erreur lors du traitement de {config_file.name}: {e}")
            failure_count += 1
    
    # Résumé final
    print("\n" + "=" * 80)
    print("RÉSUMÉ DE L'EXÉCUTION BATCH")
    print("=" * 80)
    print(f"\nTotal de configurations traitées: {len(config_files)}")
    print(f"  ✅ Succès: {success_count}")
    print(f"  ❌ Échecs: {failure_count}")
    print("\n" + "=" * 80 + "\n")


async def main():
    """Fonction principale du script."""
    args = parse_arguments()
    
    if args.config:
        # Mode single: exécuter une seule configuration
        await run_single_config(args.config, read_only=args.read_only)
    elif args.config_dir:
        # Mode batch: exécuter toutes les configurations d'un dossier
        await run_all_configs(args.config_dir, read_only=args.read_only)


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    asyncio.run(main())