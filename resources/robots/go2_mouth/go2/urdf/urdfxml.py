from urdf2mjcf.convert import convert_urdf_to_mjcf

convert_urdf_to_mjcf(
    urdf_path="/home/xf/CHANG_Linnan/Legged_pitch/resources/robots/go2_mouth/go2/urdf/go2_mouth.urdf",  # ← 确认真实文件名
    mjcf_path="/home/xf/CHANG_Linnan/Legged_pitch/resources/robots/go2_mouth/go2/urdf/go2_mouth.xml",
    copy_meshes=True
)

