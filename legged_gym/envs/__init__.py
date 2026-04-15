# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from .base.legged_robot import LeggedRobot
from .anymal_c.anymal import Anymal
from .anymal_c.mixed_terrains.anymal_c_rough_config import AnymalCRoughCfg, AnymalCRoughCfgPPO
from .anymal_c.flat.anymal_c_flat_config import AnymalCFlatCfg, AnymalCFlatCfgPPO
from .anymal_b.anymal_b_config import AnymalBRoughCfg, AnymalBRoughCfgPPO
from .cassie.cassie import Cassie
from .cassie.cassie_config import CassieRoughCfg, CassieRoughCfgPPO
from .a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from .a1.a1_torque_config import A1TorqueCfg, A1TorqueCfgPPO
from .a1.a1_torque import A1Torque
from .a1.a1_torque_ucbk_config import A1TorqueUCBKCfg, A1TorqueUCBKCfgPPO
from .a1.a1_torque_ucbk import A1TorqueUCBK
from .yuna.yuna_config import YunaCfg, YunaCfgPPO
from .a1.decimation.a1_decimation_cfg import A1DecimationCfg, A1DecimationCfgPPO
from .a1.decimation.a1_decimation import A1Decimation
from .go2.go2_torque.go2_torque_config import GO2TorqueCfg, GO2TorqueCfgPPO
from .go2.go2_torque.go2_torque import GO2Torque
from .go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from .anymal_c.anymal_c_torque_config import AnymalCTorqueCfg, AnymalCTorqueCfgPPO
from .anymal_c.anymal_c_torque import AnymalCTorque
from .a1.how_much.a1_how_much_config import A1HowMuchCfg, A1HowMuchCfgPPO
from .a1.how_much.a1_how_much import A1HowMuch

import os

from legged_gym.utils.task_registry import task_registry

task_registry.register("anymal_c_rough", Anymal, AnymalCRoughCfg(), AnymalCRoughCfgPPO())
task_registry.register("anymal_c_flat", Anymal, AnymalCFlatCfg(), AnymalCFlatCfgPPO())
task_registry.register("anymal_b", Anymal, AnymalBRoughCfg(), AnymalBRoughCfgPPO())
task_registry.register("a1", LeggedRobot, A1RoughCfg(), A1RoughCfgPPO())
task_registry.register("cassie", Cassie, CassieRoughCfg(), CassieRoughCfgPPO())
task_registry.register("a1_torque", A1Torque, A1TorqueCfg(), A1TorqueCfgPPO())
task_registry.register("a1_torque_ucbk", A1TorqueUCBK, A1TorqueUCBKCfg(), A1TorqueUCBKCfgPPO())
task_registry.register("yuna", LeggedRobot, YunaCfg(), YunaCfgPPO())
task_registry.register("a1_decimation", A1Decimation, A1DecimationCfg(), A1DecimationCfgPPO())
task_registry.register("go2_torque", GO2Torque, GO2TorqueCfg(), GO2TorqueCfgPPO())
task_registry.register("go2_rough", LeggedRobot, GO2RoughCfg(), GO2RoughCfgPPO())
task_registry.register("anymal_c_torque", AnymalCTorque, AnymalCTorqueCfg(), AnymalCTorqueCfgPPO())
task_registry.register("a1_how_much", A1HowMuch, A1HowMuchCfg(), A1HowMuchCfgPPO())


from legged_gym.envs.go2.go2_arm.go2_arm import Go2Arm
from legged_gym.envs.go2.go2_arm.go2_arm_config import Go2ArmCfg, Go2ArmCfgPPO
task_registry.register('go2_arm', Go2Arm, Go2ArmCfg(), Go2ArmCfgPPO())

from legged_gym.envs.go2.go2_mouth.go2_mouth import Go2Mouth
from legged_gym.envs.go2.go2_mouth.go2_mouth_config import Go2MouthCfg, Go2MouthCfgPPO
task_registry.register('go2_mouth', Go2Mouth, Go2MouthCfg(), Go2MouthCfgPPO())

from legged_gym.utils.task_registry_est import task_registry_est
task_registry_est.register("go2_torque_est", GO2Torque, GO2TorqueCfg(), GO2TorqueCfgPPO())
task_registry_est.register("go2_arm", Go2Arm, Go2ArmCfg(), Go2ArmCfgPPO())
