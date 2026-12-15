# Deliberately no TASK_IDS: dex_rl.task_configs attaches configs to gym specs by task
# id, and the shipped config in ../shadow_hand_lstm/ already claims this
# task's. Two packages claiming one id would let import order decide which YAML
# a run picks up, silently. These are selected by explicit --config_path.
