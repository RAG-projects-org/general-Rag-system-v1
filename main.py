from fastapi import FastAPI
from src.routes.base_router import base_router
from src.routes.data_router import data_router

app =FastAPI() 

app.include_router(base_router)
app.include_router(data_router)





