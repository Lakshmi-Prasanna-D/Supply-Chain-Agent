from pydantic import BaseModel, ConfigDict
from typing import Literal

class Observation(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    order_id: str
    delivery_status: str
    order_status: str
    days_for_shipping_real: float
    days_for_shipment_scheduled: float
    order_item_total: float
    product_name: str
    department: str
    customer_segment: str
    market: str

class ActionRequest(BaseModel):
    action: str

class Response(BaseModel):
    action: Literal["escalate_shipping", "reroute_order", "notify_customer", "do_nothing"]
    reasoning: str
