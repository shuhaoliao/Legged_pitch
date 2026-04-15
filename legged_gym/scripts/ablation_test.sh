TASK="go2_torque"
EXPERIMENT_NAME="miao_ablation_tests"
python ./ablation_tests/train_our_method.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_activation_process.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_activation_process_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_activation_process_hill_model.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_activation_process_hill_model_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
python ./ablation_tests/train_without_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_hill_model.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_hill_model_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue_activation_process.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue_activation_process_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
python ./ablation_tests/train_without_motor_fatigue_activation_process_hill_model.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
python ./ablation_tests/train_without_motor_fatigue_activation_process_hill_model_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue_hill_model.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
#python ./ablation_tests/train_without_motor_fatigue_hill_model_growth.py --headless --task $TASK --experiment_name $EXPERIMENT_NAME
