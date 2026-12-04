c = get_config()  # noqa: F821

c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 8888
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "/home/jovyan/work"
c.IdentityProvider.token = ""
c.ServerApp.password = ""
c.NotebookNotary.db_file = ":memory:"

# Only the attach kernelspec: there is a single kernel, in the kernel pod.
c.KernelSpecManager.allowed_kernelspecs = {"attached"}
c.MappingKernelManager.default_kernel_name = "attached"
