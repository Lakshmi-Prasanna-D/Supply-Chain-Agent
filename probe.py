try:
    import openenv.core.env_server as es
    print("create_fastapi_app" in dir(es))
    import inspect
    print(inspect.signature(es.create_fastapi_app))
except Exception as e:
    print(e)
