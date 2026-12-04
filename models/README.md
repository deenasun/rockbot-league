# models

- `flow-v1.pt` = flow matching planner, step 20,000 (89% on the 100 held-out sim starts)
- `mse-v1.pt` = same network trained with mse, step 20,000 (81%)
- both trained on `data/raw/v1` (200 scripted expert episodes + mirrors), 12 numbers in, 8 waypoints out

```python
from rockbot.planners.flow import FlowPlanner
planner = FlowPlanner("models/flow-v1.pt", num_steps=10)   # mse-v1.pt loads the same way
waypoints = planner.plan(state)                             # (8, 3) field-frame x, y, theta
```

ros: `ros2 launch rockbot_ros sim.launch.py planner:=flow checkpoint:=$PWD/models/flow-v1.pt`
