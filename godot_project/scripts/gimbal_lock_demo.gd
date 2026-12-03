@tool
extends Node3D
## Module 4 -- Euler (gimbal lock) vs Quaternion (slerp) side by side.
## (@tool: the cubes are drawn in the editor too, standing still there.)
## Mirrors code/Module4/quaternion.py's gimbal_lock_demo(): two cubes driven
## by Euler angles with yaw pinned at 90 deg fight each other for the same
## visual rotation (only pitch - roll is observable), while a third cube
## driven by slerp between two quaternions rotates smoothly with no lock.

var _euler_cube: MeshInstance3D
var _quat_cube: MeshInstance3D
var _t := 0.0


func _ready() -> void:
	_euler_cube = _make_cube(Vector3(-2, 1.5, 0), Color(0.9, 0.3, 0.2))
	_euler_cube.rotation_order = EULER_ORDER_XYZ

	_quat_cube = _make_cube(Vector3(2, 1.5, 0), Color(0.2, 0.7, 0.9))

	if not Engine.is_editor_hint():
		_run_gimbal_lock_test()


func _make_cube(pos: Vector3, color: Color) -> MeshInstance3D:
	var mesh_instance := MeshInstance3D.new()
	mesh_instance.mesh = BoxMesh.new()
	mesh_instance.position = pos
	var mat := StandardMaterial3D.new()
	mat.albedo_color = color
	mesh_instance.material_override = mat
	add_child(mesh_instance)
	return mesh_instance


func _process(delta: float) -> void:
	if Engine.is_editor_hint():
		return  # show the cubes in the editor, but only spin them while playing
	_t += delta

	# Euler cube: yaw pinned at 90 deg (the lock condition); pitch and roll
	# both swing but only their difference shows up on screen.
	var pitch := 20.0 * sin(_t)
	var roll := 20.0 * sin(_t) - 10.0  # pitch - roll = 10 deg, constant -> locked
	_euler_cube.rotation = Vector3(deg_to_rad(pitch), deg_to_rad(90.0), deg_to_rad(roll))

	# Quaternion cube: smooth slerp between two independent orientations,
	# never loses a degree of freedom.
	var q0 := Quaternion(Vector3.UP, deg_to_rad(0.0))
	var q1 := Quaternion(Vector3(1, 1, 0).normalized(), deg_to_rad(120.0))
	var s := (sin(_t) + 1.0) * 0.5
	_quat_cube.basis = Basis(q0.slerp(q1, s))
	
func _run_gimbal_lock_test() -> void:
	print("\n=== PENGUJIAN GIMBAL LOCK ===")

	# Kombinasi A: pitch=20, yaw=90, roll=10
	var a := (
		Basis(Vector3.BACK, deg_to_rad(10.0))
		* Basis(Vector3.UP, deg_to_rad(90.0))
		* Basis(Vector3.RIGHT, deg_to_rad(20.0))
	)

	# Kombinasi B: pitch=15, yaw=90, roll=5
	var b := (
		Basis(Vector3.BACK, deg_to_rad(5.0))
		* Basis(Vector3.UP, deg_to_rad(90.0))
		* Basis(Vector3.RIGHT, deg_to_rad(15.0))
	)

	# Kombinasi C: pitch=10, yaw=90, roll=0
	var c := (
		Basis(Vector3.BACK, deg_to_rad(0.0))
		* Basis(Vector3.UP, deg_to_rad(90.0))
		* Basis(Vector3.RIGHT, deg_to_rad(10.0))
	)

	var diff_ab := _basis_difference(a, b)
	var diff_ac := _basis_difference(a, c)

	print("Euler A: pitch=20, yaw=90, roll=10")
	print("Euler B: pitch=15, yaw=90, roll=5")
	print("Euler C: pitch=10, yaw=90, roll=0")

	print("Selisih matriks A-B: ", diff_ab)
	print("Selisih matriks A-C: ", diff_ac)

	if diff_ab < 0.00001 and diff_ac < 0.00001:
		print("HASIL: Ketiga kombinasi menghasilkan orientasi yang sama.")
	else:
		print("HASIL: Ketiga kombinasi belum menghasilkan orientasi yang sama.")

	print("=== PENGUJIAN SELESAI ===\n")


func _basis_difference(a: Basis, b: Basis) -> float:
	return max(
		max(
			max(abs(a.x.x - b.x.x), abs(a.x.y - b.x.y)),
			max(abs(a.x.z - b.x.z), abs(a.y.x - b.y.x))
		),
		max(
			max(abs(a.y.y - b.y.y), abs(a.y.z - b.y.z)),
			max(
				max(abs(a.z.x - b.z.x), abs(a.z.y - b.z.y)),
				abs(a.z.z - b.z.z)
			)
		)
	)
