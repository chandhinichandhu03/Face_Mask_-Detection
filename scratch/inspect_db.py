from app import app, db, Camera

with app.app_context():
    cameras = Camera.query.all()
    print("=== Registered Cameras in Database ===")
    for c in cameras:
        print(f"ID: {c.id} | Name: {c.name} | Source: {c.source} | Status: {c.status}")
