from fastapi import FastAPI
from app.routes import voice_router

app = FastAPI()
app.include_router(voice_router)

@app.get("/")
async def read_root():
    return {"Hello": "World"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=7001, log_level="info", reload=True)
