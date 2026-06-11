import json
from agents.run import Runner, RunConfig
from mymcps.fire_mcp import get_zones_for_departement
import numpy as np

async def run_fars_agent_for_all_zones(state, conversation_history, fars_agent, agents_to_skip):
    """Version originale utilisée par fars_local_v2. Modifiée pour boucler sur les horizons."""
    # Retrieve zones
    zones = get_zones_for_departement(int(state["departement"]), state["model_paths"], scale=state["scale"], graph_construct=state["graph_construct"])
    fars_results_aggregated = {}
    zones = np.asarray(zones).astype(int)
    
    for num_zone in zones:
        zone_output = {str(num_zone): {"horizons": {}}}
        zone_numeric_features = state.get("numeric_features_by_zone", {}).get(str(num_zone), {})
        
        for horizon in state["horizons_to_run"]:
            horizon_str = str(horizon)
            
            # Filter samples for the current zone and current horizon
            zone_horizon_samples = [s for s in state["samples"] if f"Zone {num_zone} (Horizon {horizon})" in s]
            current_zone_sample = "\n".join(zone_horizon_samples) if zone_horizon_samples else "Aucune information disponible"
            
            # Aggregate numeric features only for horizon 0
            numeric_features_text = ""
            if horizon_str == "0":
                for target_name, features in zone_numeric_features.items():
                    if features:
                        numeric_features_text += f"\nVariables importantes pour {target_name} :\n"
                        for f in features:
                            numeric_features_text += f"- {f['name']} : valeur={f['value']:.2f}, influence={f['sign']}{f['importance']:.4f}\n"

            fars_result_temp = await Runner.run(
              fars_agent,
              input=[
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "input_text",
                      "text": f"""Zone à analyser : {num_zone}
                Horizon à analyser : {horizon}
                Diagnostiques pour la zone {num_zone} (Horizon {horizon}) : 
                {current_zone_sample}
                
                Analyse numérique des variables (SHAP) : {numeric_features_text if numeric_features_text else "Non disponible"}
                Bulletin météo : {state["bulletin"]}
                Corrélation entre les target : {state["correlation_target"][0].get(str(num_zone), "Non disponible") if state["correlation_target"] else "Non disponible"}
                Targets disponibles : {state["targets"]}

                Pour calculer les niveaux de risque utilise l'outil : compute_metrics_single_model.
                IMPORTANT: Vous évaluez UNIQUEMENT l'horizon {horizon}. 
                Appelez l'outil compute_metrics_single_model avec le paramètre `texts_by_horizon` sous la forme d'un dictionnaire contenant uniquement la clé "{horizon}".
                Ensuite, dans votre réponse JSON finale, renvoyez DIRECTEMENT un objet avec les clés : class_probabilities, incertitude, expected_ordinal_score, model_influence (pour les cibles disponibles). Ne mettez pas de clé de zone ou de clé "horizons". """
                    }
                  ]
                }
              ],
              run_config=RunConfig(trace_metadata={
                "__trace_source__": "agent-builder",
                "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
              })
            )

            conversation_history.extend([item.to_input_item() for item in fars_result_temp.new_items])
            
            try:
                if hasattr(fars_result_temp.final_output, 'model_dump'):
                    horizon_output = fars_result_temp.final_output.model_dump()
                else:
                    output_text = str(fars_result_temp.final_output)
                    if "```json" in output_text:
                        output_text = output_text.split("```json")[1].split("```")[0].strip()
                    elif "```" in output_text:
                        output_text = output_text.split("```")[1].split("```")[0].strip()
                    horizon_output = json.loads(output_text)

                # Clean potential LLM formatting mistakes
                if str(num_zone) in horizon_output:
                    horizon_output = horizon_output[str(num_zone)]
                if "horizons" in horizon_output:
                    horizon_output = horizon_output["horizons"].get(horizon_str, horizon_output)
                if horizon_str in horizon_output:
                    horizon_output = horizon_output[horizon_str]
                
                # Injection des features numériques uniquement pour H0
                if horizon_str == "0":
                    horizon_output["numeric_features"] = zone_numeric_features
                    
                zone_output[str(num_zone)]["horizons"][horizon_str] = horizon_output
                
            except Exception as e:
                print(f"Error parsing FARS result for zone {num_zone} horizon {horizon}: {e}")

        fars_results_aggregated.update(zone_output)

    agents_status = {
        "CorrTarget": "skipped" if "CorrTarget" in agents_to_skip else "executed",
        "Season": "skipped" if "Season" in agents_to_skip else "executed",
        "Diagnostic": "skipped" if "Diagnostic" in agents_to_skip else "executed",
        "Feature": "skipped" if "Feature" in agents_to_skip else "executed"
    }

    return {
      "output_text": json.dumps(fars_results_aggregated, ensure_ascii=False),
      "output_parsed": fars_results_aggregated,
      "targets_used": state["targets"],
      "agents_status": agents_status
    }

async def run_fars_agent_for_all_zones_discussion(state, conversation_history, fars_agent, agents_to_skip):
    """Nouvelle version utilisant la discussion multi-agents pour fars_local_v3."""
    zones = get_zones_for_departement(int(state["departement"]), state["model_paths"], scale=state["scale"], graph_construct=state["graph_construct"])
    fars_results_aggregated = {}
    zones = np.asarray(zones).astype(int)
    for num_zone in zones:
        # Get structured justifications for the current zone
        justifications = get_zone_justifications(state, num_zone)
        current_zone_sample = "\n".join([f"- {t}: {j}" for t, j in justifications.items()]) if justifications else "Aucune information disponible"
        justifications_json = json.dumps(justifications, ensure_ascii=False)
        
        # Aggregate numeric features for this zone
        zone_numeric_features = state.get("numeric_features_by_zone", {}).get(str(num_zone), {})
        numeric_features_text = ""
        for target_name, features in zone_numeric_features.items():
            if features:
                numeric_features_text += f"\nVariables importantes pour {target_name} :\n"
                for f in features:
                    numeric_features_text += f"- {f['name']} : valeur={f['value']:.2f} (min={f['min']:.2f}, max={f['max']:.2f}), influence={f['sign']}{f['importance']:.4f}\n"

        fars_result_temp = await Runner.run(
          fars_agent,
          input=[
            {
              "role": "user",
              "content": [
                {
                  "type": "input_text",
                  "text": f"""Zone à analyser : {num_zone}

                Bulletins individuels par target pour la zone {num_zone} :
                {justifications_json}
                
                Analyse numérique des variables (SHAP) :
                {numeric_features_text if numeric_features_text else "Non disponible"}
                
                Bulletin météo : 
                {state["bulletin"]}
                
                Corrélation entre les targets : 
                {state["correlation_target"][0].get(str(num_zone), "Non disponible") if state["correlation_target"] else "Non disponible"}

                INSTRUCTION CRITIQUE :
                Pour calculer les niveaux de risque, utilisez l'outil compute_metrics_agent_discussion avec un dictionnaire 'bulletins' regroupant les informations par target ({', '.join(state['targets'])}).
                IMPORTANT: Inclure 'model_influence' UNIQUEMENT pour les targets disponibles listées ci-dessus. """
                }
              ]
            }
          ],
          run_config=RunConfig(trace_metadata={
            "__trace_source__": "agent-builder",
            "workflow_id": "wf_69285d71a3708190ab4116b46194d25f07d69a62988ced72"
          })
        )

        conversation_history.extend([item.to_input_item() for item in fars_result_temp.new_items])
        
        try:
            if hasattr(fars_result_temp.final_output, 'model_dump'):
                zone_output = fars_result_temp.final_output.model_dump()
            else:
                output_text = str(fars_result_temp.final_output)
                if "```json" in output_text:
                    output_text = output_text.split("```json")[1].split("```")[0].strip()
                elif "```" in output_text:
                    output_text = output_text.split("```")[1].split("```")[0].strip()
                zone_output = json.loads(output_text)

            keys_to_fix = [k for k in zone_output.keys() if "num_zone" in str(k).lower()]
            for k in keys_to_fix:
                zone_output[str(num_zone)] = zone_output.pop(k)
            if str(num_zone) not in zone_output and len(zone_output) == 1:
                 single_key = next(iter(zone_output))
                 zone_output[str(num_zone)] = zone_output.pop(single_key)
            
            # Injection des features numériques
            if str(num_zone) in zone_output:
                zone_output[str(num_zone)]["numeric_features"] = zone_numeric_features
                # Clean up horizons > 0 to not duplicate numeric_features
                horizons_dict = zone_output[str(num_zone)].get("horizons", {})
                for h_key, h_val in horizons_dict.items():
                    if str(h_key) != "0" and isinstance(h_val, dict):
                        h_val.pop("numeric_features", None)

            fars_results_aggregated.update(zone_output)
        except Exception as e:
            print(f"Error parsing FARS result (discussion) for zone {num_zone}: {e}")

    agents_status = {
        "CorrTarget": "skipped" if "CorrTarget" in agents_to_skip else "executed",
        "Season": "skipped" if "Season" in agents_to_skip else "executed",
        "Diagnostic": "skipped" if "Diagnostic" in agents_to_skip else "executed",
        "Feature": "skipped" if "Feature" in agents_to_skip else "executed"
    }

    return {
      "output_text": json.dumps(fars_results_aggregated, ensure_ascii=False),
      "output_parsed": fars_results_aggregated,
      "targets_used": state["targets"],
      "agents_status": agents_status
    }

def add_sample_result(state, num_zone, target, justification):
    """Stocke une justification de manière structurée dans l'état."""
    if "structured_samples" not in state:
        state["structured_samples"] = {}
    
    zone_key = str(num_zone)
    if zone_key not in state["structured_samples"]:
        state["structured_samples"][zone_key] = {}
        
    state["structured_samples"][zone_key][target] = justification
    
    # On garde aussi la compatibilité avec l'ancien format si nécessaire (ex: pour d'autres agents)
    if "samples" not in state:
        state["samples"] = []
    state["samples"].append(f"Zone {num_zone}: {justification}")

def get_zone_justifications(state, num_zone):
    """Récupère le dictionnaire des justifications par target pour une zone."""
    return state.get("structured_samples", {}).get(str(num_zone), {})