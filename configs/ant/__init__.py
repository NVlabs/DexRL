# Isaac Lab's direct ant id only. The C51 support in these YAMLs is a
# per-task constant sized for Isaac-Ant-Direct's value scale (v_max 2239
# SAC / 1082 TD3); the manager-based "Isaac-Ant" runs ~30x smaller and
# would land in a handful of bins — an unbound id fails loud at resolve,
# which beats silently clipping. Run that id via an explicit --config_path.
TASK_IDS = (
    "Isaac-Ant-Direct",
)
