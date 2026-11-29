from app import app, init_models

init_models()  # load the Face Mesh model once, at start-up

if __name__ == "__main__":
    app.run()
