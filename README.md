rendszer

Csomagok
dvrk_marker_project/
|-- dvrk_marker_interfaces/        # ament_cmake - egyedi action: PickPlace.action
`-- dvrk_interactive_marker/       # ament_python - a node-ok
    |-- dvrk_interactive_marker/
    |   |-- marker_server.py       # NODE: interaktiv marker + megfogas + menu (action kliens)
    |   |-- psm_pick_place.py      # NODE: PickPlace action szerver + ~/go_home service
    |   |-- fake_psm.py            # NODE: egyszeru PSM-szimulator (dVRK nelkuli teszthez)
    |   |-- psm_interface.py       # PSM topicok burkolasa (PoseStamped/TransformStamped auto)
    |   |-- grasp_logic.py         # megfogas allapotgep (ROS-fuggetlen)
    |   |-- trajectory.py          # linearis / koriv trajektoriak (ROS-fuggetlen)
    |   |-- pick_place_plan.py     # pick & place fazisai (ROS-fuggetlen)
    |   |-- sim_core.py            # PSM mozgas + teljes pick & place ROS nelkul
    |   |-- grasp_oracle.py        # a "valosag" a tanito adatokhoz (csipesz-geometria)
    |   |-- train_grasp_model.py   # MLP tanitasa (scikit-learn)
    |   |-- learned_grasp.py       # a betanitott halo futtatasa numpy-val
    |   |-- llm_tools.py           # LLM eszkozok, ellenorzo reteg, Ollama kliens, agens
    |   |-- nl_command_node.py     # NODE: termeszetes nyelvu vezerles
    |   |-- nl_chat.py             # terminalos chat a robothoz
    |   |-- rl_env.py              # RL feladat: megfigyeles, cselekves, jutalom
    |   |-- train_rl.py            # PPO tanitas (stable-baselines3)
    |   |-- rl_policy.py           # a betanitott policy futtatasa numpy-val
    |   `-- rl_pilot.py            # NODE: RL pilota (~/run service)
    |-- models/grasp_model.npz     # a betanitott sulyok
    |-- launch/dvrk_marker.launch.py
    |-- config/params.yaml
    |-- rviz/dvrk_marker.rviz
    `-- test/                      # 49 pytest teszt

Futtatas
A) Gyors proba dVRK nelkul (fake PSM)

ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake
B) A valodi dVRK kinematikai szimulatorral

source ~/dvrk2_ws/install/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=dvrk

# action meghivasa kezzel, feedbackkel
ros2 action send_goal --feedback /pick_place dvrk_marker_interfaces/action/PickPlace \
  "{pick_position: {x: -0.05, y: 0.08, z: -0.14}, place_position: {x: 0.03, y: 0.05, z: -0.14}}"

# kar a kezdopozicioba
ros2 service call /psm_pick_place/go_home std_srvs/srv/Trigger

# a targy allapota es pozicioja
ros2 topic echo /dvrk_marker_server/object_state
ros2 topic echo /dvrk_marker_server/object_pose

# kezi megfogas: nyisd ki, majd zard a csipeszt, amikor a TCP a gombnel van
ros2 topic pub --once /PSM1/jaw/servo_jp sensor_msgs/msg/JointState "{position: [0.8]}"
ros2 topic pub --once /PSM1/jaw/servo_jp sensor_msgs/msg/JointState "{position: [0.0]}"
AI bovites: tanult megfogas-felismero

A megfogast kezzel irt szabaly helyett egy betanitott neuralis halo (MLP) is
eldontheti. Reszletek, eredmenyek es a bemutato menete: docs/AI_MEGFOGAS.md

python3 -m dvrk_interactive_marker.train_grasp_model   # tanitas (scikit-learn kell)
# RViz menu: "Megfogas mod valtasa (szabaly / tanult)", vagy params.yaml: grasp_mode: learned

AI bovites: termeszetes nyelvu vezerles helyi LLM-mel (Ollama)

Magyarul irt utasitasbol (pl. "valts tanult modra es vidd at a gombot") az LLM
tool callinggal eszkozhivasokat csinal, egy ellenorzo reteg utan ezek a
marker_server service-eit hivjak. Reszletek: docs/AI_LLM_VEZERLES.md

ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake llm:=true
ros2 run dvrk_interactive_marker nl_chat      # masik terminalban

AI bovites: RL pilota (megerositeses tanulas, PPO)

A pick & place-t egy neuralis halo probalkozassal tanulja meg (nincs kezzel
irt fazislista). Tanitas, jutalom, futtatas: docs/AI_RL.md

python3 -m dvrk_interactive_marker.train_rl    # tanitas (PyTorch + stable-baselines3 kell)
# RViz menu: "AI pilota: felvesz es lerak (RL)", vagy: ros2 service call /rl_pilot/run std_srvs/srv/Trigger

Tesztek (ROS nelkul is futnak)
bash
cd ~/ros2_ws/src/dvrk_marker_project/dvrk_interactive_marker
python3 -m pytest test/ -v
ROS kommunikacio osszefoglalva
Nev	Tipus	Ki -> ki
/PSM1/measured_cp	topic (TransformStamped vagy PoseStamped)	dVRK/fake -> marker_server, psm_pick_place
/PSM1/jaw/measured_js	topic sensor_msgs/JointState	dVRK/fake -> marker_server, psm_pick_place
/PSM1/servo_cp	topic	psm_pick_place -> dVRK/fake
/PSM1/jaw/servo_jp	topic sensor_msgs/JointState	psm_pick_place -> dVRK/fake
/dvrk_marker/*	interaktiv marker protokoll	marker_server <-> RViz
/pick_place	action dvrk_marker_interfaces/PickPlace	marker_server (kliens) -> psm_pick_place (szerver)
/psm_pick_place/go_home	service std_srvs/Trigger	barki -> psm_pick_place
/dvrk_marker_server/object_pose	topic PoseStamped	marker_server -> barki
/dvrk_marker_server/object_state	topic String	marker_server -> barki
/dvrk_marker_server/scene	topic MarkerArray	marker_server -> RViz
TF PSM1_base_link -> graspable_object, -> camera	tf2	marker_server, static publisher
Parameterek

Minden fontos ertek a config/params.yaml-ban van: kezdo- es celpozicio, megfogasi sugar, a csipesz kuszobei (hiszterezis), sebessegek, a megkozelitesi magassag. A --symlink-install miatt a modositashoz nem kell ujrabuildelni.