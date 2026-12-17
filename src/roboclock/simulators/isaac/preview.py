"""Opt-in camera sampling for interactive Isaac sessions."""


class Preview:
    def __init__(self, enabled):
        self.enabled = enabled
        self.context = None

    def start(self, world):
        import carb

        settings = carb.settings.get_settings()
        self.original = {}
        for key, value in {
            "/rtx/reflections/enabled": False,
            "/rtx/indirectDiffuse/enabled": False,
            "/rtx/ambientOcclusion/enabled": False,
            "/rtx/post/aa/op": 0,
        }.items():
            self.original[key] = settings.get(key)
            settings.set(key, value)
        self.context = world.get_physics_context()
        self.sync = self.context.get_physx_update_transformations_settings()
        self.context.set_physx_update_transformations_settings(False, False)

    def render(self):
        import omni.physx

        from roboclock.simulators.isaac.rendering import capture_camera

        omni.physx.get_physx_interface().update_transformations(False, True)
        # After a stage reset even two World.render() calls can leave the
        # annotators returning the initial RGB and depth buffers indefinitely.
        capture_camera(1)

    def close(self):
        if self.context is not None:
            import carb

            self.context.set_physx_update_transformations_settings(*self.sync)
            settings = carb.settings.get_settings()
            for key, value in self.original.items():
                if value is not None:
                    settings.set(key, value)
            self.context = None
