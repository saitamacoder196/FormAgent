# FormAgent - Chat-based Form Filling Agent với LangChain

## 📋 Tổng quan

FormAgent là một hệ thống agent thông minh sử dụng LangChain để tự động nhận diện và thu thập thông tin từ cuộc trò chuyện tự nhiên của người dùng. Agent sẽ map các thông tin này vào các field được định nghĩa trong schema (giống như một form), sau đó xác nhận với người dùng trước khi lưu vào database.

## 🎯 Mục tiêu

- ✅ Tự động detect và extract thông tin từ conversation
- ✅ Mapping thông tin vào schema được định nghĩa trước
- ✅ Hỏi lại thông tin còn thiếu hoặc không rõ ràng
- ✅ Confirm với người dùng trước khi lưu
- ✅ Lưu trữ dữ liệu vào database

## 🏗️ Kiến trúc tổng quan

```
┌─────────────────────────────────────────────────────────────┐
│                         User Input                          │
│                    (Natural Language)                       │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    LangChain Agent                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  1. Intent Recognition                                │  │
│  │  2. Information Extraction                            │  │
│  │  3. Schema Validation                                 │  │
│  │  4. Missing Fields Detection                          │  │
│  └──────────────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Form State Manager                       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  - Current Field Values                               │  │
│  │  - Missing Fields                                     │  │
│  │  - Validation Status                                  │  │
│  └──────────────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Confirmation & Response                        │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  - Ask for missing information                        │  │
│  │  - Show summary for confirmation                      │  │
│  │  - Handle user feedback                               │  │
│  └──────────────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼ (User confirms)
┌─────────────────────────────────────────────────────────────┐
│                    Database Layer                           │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  - Save validated data                                │  │
│  │  - Return confirmation                                │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 Tech Stack đề xuất

### Backend
- **Python 3.11+**: Ngôn ngữ chính
- **LangChain**: Framework cho LLM agent
- **Pydantic**: Schema validation và data modeling
- **FastAPI**: REST API framework
- **SQLAlchemy**: ORM cho database
- **PostgreSQL/MongoDB**: Database lưu trữ

### LLM Provider
- **OpenAI GPT-4**: Hoặc
- **Anthropic Claude**: Hoặc
- **Open-source LLM**: Ollama, LLaMA, etc.

## 📝 Cách thực hiện

### Phase 1: Định nghĩa Schema

Sử dụng Pydantic để định nghĩa form schema:

```python
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import date

class CustomerRegistrationForm(BaseModel):
    """Schema cho form đăng ký khách hàng"""

    # Required fields
    full_name: str = Field(
        description="Họ và tên đầy đủ của khách hàng"
    )
    email: str = Field(
        description="Địa chỉ email"
    )
    phone: str = Field(
        description="Số điện thoại"
    )

    # Optional fields
    date_of_birth: Optional[date] = Field(
        None,
        description="Ngày sinh (định dạng: DD/MM/YYYY)"
    )
    address: Optional[str] = Field(
        None,
        description="Địa chỉ nhà"
    )
    city: Optional[str] = Field(
        None,
        description="Thành phố"
    )
    interests: Optional[List[str]] = Field(
        None,
        description="Sở thích (có thể nhiều lựa chọn)"
    )

    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError('Email không hợp lệ')
        return v

    @validator('phone')
    def validate_phone(cls, v):
        # Remove spaces and special characters
        cleaned = ''.join(filter(str.isdigit, v))
        if len(cleaned) < 10:
            raise ValueError('Số điện thoại phải có ít nhất 10 chữ số')
        return cleaned
```

### Phase 2: Xây dựng Form State Manager

Quản lý trạng thái của form trong quá trình conversation:

```python
from typing import Dict, Any, List, Set
from enum import Enum

class FormStatus(Enum):
    COLLECTING = "collecting"  # Đang thu thập thông tin
    REVIEWING = "reviewing"    # Đang review với user
    CONFIRMED = "confirmed"    # User đã confirm
    SAVED = "saved"           # Đã lưu vào DB

class FormStateManager:
    """Quản lý state của form trong conversation"""

    def __init__(self, schema_class: type[BaseModel]):
        self.schema_class = schema_class
        self.collected_data: Dict[str, Any] = {}
        self.status = FormStatus.COLLECTING
        self.conversation_history: List[Dict] = []

    def update_field(self, field_name: str, value: Any) -> bool:
        """Update một field với giá trị mới"""
        try:
            # Validate field exists in schema
            if field_name not in self.schema_class.__fields__:
                return False

            self.collected_data[field_name] = value
            return True
        except Exception as e:
            print(f"Error updating field {field_name}: {e}")
            return False

    def get_missing_required_fields(self) -> List[str]:
        """Lấy danh sách các field bắt buộc còn thiếu"""
        missing = []
        for field_name, field_info in self.schema_class.__fields__.items():
            if field_info.required and field_name not in self.collected_data:
                missing.append(field_name)
        return missing

    def get_field_description(self, field_name: str) -> str:
        """Lấy mô tả của field để hỏi user"""
        field_info = self.schema_class.__fields__.get(field_name)
        if field_info and field_info.field_info.description:
            return field_info.field_info.description
        return field_name

    def validate_current_data(self) -> tuple[bool, List[str]]:
        """Validate data hiện tại với schema"""
        try:
            self.schema_class(**self.collected_data)
            return True, []
        except ValidationError as e:
            errors = [err['msg'] for err in e.errors()]
            return False, errors

    def is_complete(self) -> bool:
        """Check xem đã thu thập đủ thông tin required chưa"""
        missing = self.get_missing_required_fields()
        return len(missing) == 0

    def get_summary(self) -> str:
        """Tạo summary của data đã thu thập để confirm với user"""
        summary = "📋 **Thông tin đã thu thập:**\n\n"
        for field_name, value in self.collected_data.items():
            field_desc = self.get_field_description(field_name)
            summary += f"- **{field_desc}**: {value}\n"
        return summary
```

### Phase 3: Xây dựng LangChain Agent

Tạo agent với các tools để extract và quản lý thông tin:

```python
from langchain.agents import Tool, AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import SystemMessage
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

class FormAgentBuilder:
    """Builder cho Form Agent sử dụng LangChain"""

    def __init__(self, schema_class: type[BaseModel], llm_model: str = "gpt-4"):
        self.schema_class = schema_class
        self.state_manager = FormStateManager(schema_class)
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    def _create_system_prompt(self) -> str:
        """Tạo system prompt cho agent"""
        schema_fields = []
        for field_name, field_info in self.schema_class.__fields__.items():
            required = "BẮT BUỘC" if field_info.required else "Tùy chọn"
            desc = field_info.field_info.description or field_name
            schema_fields.append(f"  - {field_name} ({required}): {desc}")

        fields_text = "\n".join(schema_fields)

        return f"""Bạn là một AI assistant thông minh, nhiệm vụ của bạn là thu thập thông tin từ người dùng theo form schema sau:

{fields_text}

**Nhiệm vụ của bạn:**

1. **DETECT & EXTRACT**: Phân tích message của user và extract các thông tin tương ứng với các field trong schema
   - Nhận diện intent và thông tin từ ngôn ngữ tự nhiên
   - Extract và map vào đúng field
   - Xử lý các format khác nhau (ví dụ: ngày tháng, số điện thoại)

2. **VALIDATE**: Kiểm tra tính hợp lệ của thông tin
   - Đảm bảo format đúng
   - Kiểm tra logic (ví dụ: email phải có @)

3. **ASK FOR MISSING**: Nếu còn thiếu thông tin BẮT BUỘC
   - Hỏi một cách tự nhiên và thân thiện
   - Giải thích tại sao cần thông tin đó
   - Không hỏi quá nhiều field cùng lúc (tối đa 2-3 fields)

4. **CONFIRM**: Khi đã có đủ thông tin BẮT BUỘC
   - Hiển thị tất cả thông tin đã thu thập
   - Hỏi user xác nhận: "Thông tin trên có chính xác không?"
   - Cho phép user chỉnh sửa nếu cần

5. **SAVE**: Sau khi user confirm "OK", "Đúng rồi", "Chính xác"
   - Gọi function save_to_database
   - Thông báo đã lưu thành công

**Lưu ý:**
- Luôn lịch sự và thân thiện
- Hiểu ngữ cảnh của conversation
- Linh hoạt với nhiều cách diễn đạt khác nhau
- Không bắt buộc user theo format cứng nhắc
"""

    def _create_tools(self) -> List[Tool]:
        """Tạo các tools cho agent"""

        def extract_and_update_fields(user_message: str) -> str:
            """Extract thông tin từ user message và update vào state"""
            # Tool này sẽ được gọi bởi LLM với extracted data
            # LLM sẽ tự động phân tích và gọi với params phù hợp
            return "Đã extract và update thông tin từ message"

        def update_field_tool(field_name: str, value: str) -> str:
            """Update một field cụ thể"""
            success = self.state_manager.update_field(field_name, value)
            if success:
                return f"Đã cập nhật {field_name} = {value}"
            return f"Không thể cập nhật {field_name}"

        def get_missing_fields_tool() -> str:
            """Lấy danh sách fields còn thiếu"""
            missing = self.state_manager.get_missing_required_fields()
            if not missing:
                return "Đã có đủ thông tin bắt buộc"

            descriptions = [
                self.state_manager.get_field_description(f) for f in missing
            ]
            return f"Còn thiếu: {', '.join(descriptions)}"

        def show_summary_tool() -> str:
            """Hiển thị summary để confirm"""
            return self.state_manager.get_summary()

        def save_to_database_tool() -> str:
            """Lưu dữ liệu vào database"""
            if not self.state_manager.is_complete():
                return "Chưa thể lưu, còn thiếu thông tin bắt buộc"

            is_valid, errors = self.state_manager.validate_current_data()
            if not is_valid:
                return f"Dữ liệu không hợp lệ: {', '.join(errors)}"

            # TODO: Implement actual database save
            # db.save(self.state_manager.collected_data)

            self.state_manager.status = FormStatus.SAVED
            return "✅ Đã lưu thông tin vào database thành công!"

        return [
            Tool(
                name="update_field",
                func=update_field_tool,
                description="Update một field với giá trị mới. Input: field_name, value"
            ),
            Tool(
                name="get_missing_fields",
                func=get_missing_fields_tool,
                description="Lấy danh sách các field bắt buộc còn thiếu"
            ),
            Tool(
                name="show_summary",
                func=show_summary_tool,
                description="Hiển thị summary của tất cả thông tin đã thu thập"
            ),
            Tool(
                name="save_to_database",
                func=save_to_database_tool,
                description="Lưu dữ liệu vào database sau khi user confirm"
            )
        ]

    def build(self) -> AgentExecutor:
        """Build và return agent executor"""
        tools = self._create_tools()
        system_prompt = self._create_system_prompt()

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])

        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=tools,
            prompt=prompt
        )

        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            memory=self.memory,
            verbose=True,
            max_iterations=5
        )

        return agent_executor
```

### Phase 4: Cải thiện với Structured Output

Sử dụng LangChain's Structured Output để agent tự động extract thông tin:

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

class EnhancedFormAgent:
    """Form Agent với Structured Output Parsing"""

    def __init__(self, schema_class: type[BaseModel]):
        self.schema_class = schema_class
        self.state_manager = FormStateManager(schema_class)
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)

        # Tạo parser cho structured output
        self.parser = JsonOutputParser(pydantic_object=schema_class)

    def extract_information(self, conversation_text: str) -> Dict[str, Any]:
        """Extract thông tin từ conversation sử dụng structured output"""

        prompt = PromptTemplate(
            template="""Phân tích đoạn hội thoại sau và extract thông tin theo schema.
            Chỉ extract thông tin mà bạn tự tin, không đoán.
            Nếu không tìm thấy thông tin cho field nào thì không cần return field đó.

Schema:
{format_instructions}

Conversation:
{conversation}

Return JSON với các field đã extract được:""",
            input_variables=["conversation"],
            partial_variables={
                "format_instructions": self.parser.get_format_instructions()
            }
        )

        chain = prompt | self.llm | self.parser
        extracted = chain.invoke({"conversation": conversation_text})

        return extracted

    def process_message(self, user_message: str) -> str:
        """Process user message và return response"""

        # 1. Extract information từ message
        self.state_manager.conversation_history.append({
            "role": "user",
            "content": user_message
        })

        # Build full conversation context
        conversation_text = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.state_manager.conversation_history
        ])

        extracted = self.extract_information(conversation_text)

        # 2. Update state với thông tin mới
        for field_name, value in extracted.items():
            self.state_manager.update_field(field_name, value)

        # 3. Check nếu user đang confirm
        confirm_keywords = ["ok", "đúng", "chính xác", "correct", "yes", "xác nhận"]
        is_confirming = any(kw in user_message.lower() for kw in confirm_keywords)

        if is_confirming and self.state_manager.status == FormStatus.REVIEWING:
            # User đã confirm, save vào DB
            is_valid, errors = self.state_manager.validate_current_data()
            if is_valid:
                # TODO: Save to actual database
                self.state_manager.status = FormStatus.SAVED
                response = "✅ Cảm ơn bạn! Thông tin đã được lưu thành công vào hệ thống."
            else:
                response = f"⚠️ Có lỗi khi validate: {', '.join(errors)}\nVui lòng kiểm tra lại thông tin."

        # 4. Check xem còn thiếu field nào không
        elif self.state_manager.is_complete():
            # Đủ thông tin rồi, show summary để confirm
            self.state_manager.status = FormStatus.REVIEWING
            summary = self.state_manager.get_summary()
            response = f"{summary}\n\nThông tin trên có chính xác không? (Trả lời 'OK' để xác nhận)"

        else:
            # Còn thiếu thông tin, hỏi tiếp
            missing = self.state_manager.get_missing_required_fields()
            if len(missing) > 0:
                # Chỉ hỏi 1-2 fields một lúc
                to_ask = missing[:2]
                questions = []
                for field in to_ask:
                    desc = self.state_manager.get_field_description(field)
                    questions.append(f"- {desc}")

                response = f"Tôi cần thêm một số thông tin:\n" + "\n".join(questions)
            else:
                response = "Cảm ơn bạn! Tôi đã ghi nhận thông tin."

        # Save response to history
        self.state_manager.conversation_history.append({
            "role": "assistant",
            "content": response
        })

        return response
```

### Phase 5: Database Layer

Implement lớp database để lưu trữ:

```python
from sqlalchemy import create_engine, Column, Integer, String, DateTime, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()

class FormSubmission(Base):
    """Model cho form submission trong database"""
    __tablename__ = 'form_submissions'

    id = Column(Integer, primary_key=True)
    form_type = Column(String(100), nullable=False)  # Tên form schema
    data = Column(JSON, nullable=False)  # Dữ liệu form dạng JSON
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    status = Column(String(50), default='submitted')

class DatabaseManager:
    """Quản lý kết nối và operations với database"""

    def __init__(self, database_url: str):
        self.engine = create_engine(database_url)
        Base.metadata.create_all(self.engine)
        Session = sessionmaker(bind=self.engine)
        self.session = Session()

    def save_form_submission(
        self,
        form_type: str,
        data: Dict[str, Any]
    ) -> FormSubmission:
        """Lưu form submission vào database"""
        submission = FormSubmission(
            form_type=form_type,
            data=data
        )
        self.session.add(submission)
        self.session.commit()
        self.session.refresh(submission)
        return submission

    def get_submission_by_id(self, submission_id: int) -> Optional[FormSubmission]:
        """Lấy submission theo ID"""
        return self.session.query(FormSubmission).filter_by(id=submission_id).first()

    def update_submission(
        self,
        submission_id: int,
        data: Dict[str, Any]
    ) -> Optional[FormSubmission]:
        """Update submission"""
        submission = self.get_submission_by_id(submission_id)
        if submission:
            submission.data = data
            submission.updated_at = datetime.utcnow()
            self.session.commit()
            self.session.refresh(submission)
        return submission
```

### Phase 6: API Endpoints với FastAPI

Tạo REST API để interact với agent:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="FormAgent API")

# Store active sessions (trong production nên dùng Redis)
active_sessions: Dict[str, EnhancedFormAgent] = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str
    form_type: str = "CustomerRegistration"

class ChatResponse(BaseModel):
    session_id: str
    response: str
    status: str
    collected_data: Optional[Dict[str, Any]] = None

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint để interact với agent"""

    # Get or create session
    if request.session_id not in active_sessions:
        # TODO: Map form_type to actual schema class
        schema_class = CustomerRegistrationForm
        active_sessions[request.session_id] = EnhancedFormAgent(schema_class)

    agent = active_sessions[request.session_id]

    # Process message
    response = agent.process_message(request.message)

    return ChatResponse(
        session_id=request.session_id,
        response=response,
        status=agent.state_manager.status.value,
        collected_data=agent.state_manager.collected_data
    )

@app.get("/session/{session_id}/status")
async def get_session_status(session_id: str):
    """Lấy trạng thái của session"""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    agent = active_sessions[session_id]
    return {
        "session_id": session_id,
        "status": agent.state_manager.status.value,
        "collected_data": agent.state_manager.collected_data,
        "missing_fields": agent.state_manager.get_missing_required_fields()
    }

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Xóa session"""
    if session_id in active_sessions:
        del active_sessions[session_id]
    return {"message": "Session deleted"}
```

## 🎯 Flow hoạt động chi tiết

### Ví dụ Conversation Flow:

```
👤 User: "Xin chào, tôi muốn đăng ký"

🤖 Agent: "Chào bạn! Tôi sẽ giúp bạn đăng ký.
         Bạn có thể cho tôi biết họ tên và email của bạn không?"

👤 User: "Tên tôi là Nguyễn Văn An, email anvn@gmail.com"

🤖 Agent: [Detects: full_name="Nguyễn Văn An", email="anvn@gmail.com"]
         "Cảm ơn bạn An! Bạn có thể cho tôi số điện thoại để liên lạc không?"

👤 User: "0912345678"

🤖 Agent: [Detects: phone="0912345678"]
         [Checks: All required fields collected ✅]

         "📋 Thông tin đã thu thập:

         - Họ và tên: Nguyễn Văn An
         - Email: anvn@gmail.com
         - Số điện thoại: 0912345678

         Thông tin trên có chính xác không? (Trả lời 'OK' để xác nhận)"

👤 User: "OK"

🤖 Agent: [Validates data ✅]
         [Saves to database ✅]

         "✅ Cảm ơn bạn! Thông tin đã được lưu thành công vào hệ thống."
```

## 🚀 Các tính năng nâng cao

### 1. Multi-turn Clarification

Khi thông tin không rõ ràng, agent hỏi lại:

```python
class ClarificationManager:
    """Quản lý việc hỏi lại khi thông tin không rõ ràng"""

    def __init__(self):
        self.clarification_attempts: Dict[str, int] = {}
        self.max_attempts = 3

    def need_clarification(self, field_name: str, confidence: float) -> bool:
        """Check xem có cần hỏi lại không"""
        if confidence < 0.7:  # Threshold
            attempts = self.clarification_attempts.get(field_name, 0)
            return attempts < self.max_attempts
        return False

    def generate_clarification_question(
        self,
        field_name: str,
        detected_value: Any
    ) -> str:
        """Tạo câu hỏi để clarify"""
        self.clarification_attempts[field_name] = \
            self.clarification_attempts.get(field_name, 0) + 1

        return f"Bạn có thể xác nhận lại {field_name} là '{detected_value}' không?"
```

### 2. Context-aware Extraction

Agent hiểu ngữ cảnh và extract thông minh hơn:

```python
# Ví dụ: User nói "tôi ở Hà Nội"
# Agent hiểu "Hà Nội" là city, không phải address
```

### 3. Multi-language Support

Support nhiều ngôn ngữ:

```python
class MultilingualFormAgent(EnhancedFormAgent):
    """Form Agent với support đa ngôn ngữ"""

    def __init__(self, schema_class: type[BaseModel], language: str = "vi"):
        super().__init__(schema_class)
        self.language = language

        # Load language-specific prompts
        self.prompts = self._load_prompts(language)
```

### 4. Validation với External APIs

Validate thông tin với external services:

```python
class ExternalValidator:
    """Validate thông tin với external APIs"""

    async def validate_email(self, email: str) -> bool:
        """Validate email exists"""
        # Call email validation API
        pass

    async def validate_phone(self, phone: str) -> bool:
        """Validate phone number"""
        # Call phone validation API
        pass
```

## 📊 Testing Strategy

### Unit Tests

```python
import pytest
from your_module import FormStateManager, CustomerRegistrationForm

def test_form_state_manager():
    """Test FormStateManager"""
    manager = FormStateManager(CustomerRegistrationForm)

    # Test update field
    assert manager.update_field("full_name", "Test User")
    assert manager.collected_data["full_name"] == "Test User"

    # Test missing fields
    missing = manager.get_missing_required_fields()
    assert "email" in missing
    assert "phone" in missing

    # Test completion
    assert not manager.is_complete()

    manager.update_field("email", "test@example.com")
    manager.update_field("phone", "0123456789")

    assert manager.is_complete()

def test_enhanced_form_agent():
    """Test EnhancedFormAgent"""
    agent = EnhancedFormAgent(CustomerRegistrationForm)

    # Test extraction
    response = agent.process_message("Tên tôi là John, email john@test.com")

    assert "full_name" in agent.state_manager.collected_data
    assert agent.state_manager.collected_data["full_name"] == "John"
```

### Integration Tests

```python
def test_complete_flow():
    """Test toàn bộ flow từ đầu đến cuối"""
    agent = EnhancedFormAgent(CustomerRegistrationForm)

    # Step 1: Initial message
    response1 = agent.process_message("Tôi muốn đăng ký")
    assert "thông tin" in response1.lower()

    # Step 2: Provide info
    response2 = agent.process_message(
        "Tên tôi là Test, email test@mail.com, sdt 0123456789"
    )
    assert "chính xác" in response2.lower()

    # Step 3: Confirm
    response3 = agent.process_message("OK")
    assert "thành công" in response3.lower()
    assert agent.state_manager.status == FormStatus.SAVED
```

## 🔒 Security Considerations

### 1. Input Validation

```python
from pydantic import validator
import re

class SecureCustomerForm(BaseModel):
    email: str

    @validator('email')
    def validate_email_security(cls, v):
        # Prevent injection
        if re.search(r'[<>"\']', v):
            raise ValueError('Email chứa ký tự không hợp lệ')
        return v
```

### 2. Rate Limiting

```python
from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("10/minute")  # Limit 10 requests per minute
async def chat(request: Request, chat_request: ChatRequest):
    # ...
    pass
```

### 3. Data Encryption

```python
from cryptography.fernet import Fernet

class SecureDataManager:
    """Mã hóa dữ liệu nhạy cảm trước khi lưu"""

    def __init__(self, encryption_key: bytes):
        self.cipher = Fernet(encryption_key)

    def encrypt_field(self, value: str) -> str:
        """Mã hóa field"""
        return self.cipher.encrypt(value.encode()).decode()

    def decrypt_field(self, encrypted_value: str) -> str:
        """Giải mã field"""
        return self.cipher.decrypt(encrypted_value.encode()).decode()
```

## 📈 Performance Optimization

### 1. Caching

```python
from functools import lru_cache
import redis

class CachedFormAgent(EnhancedFormAgent):
    """Form Agent với caching"""

    def __init__(self, schema_class: type[BaseModel]):
        super().__init__(schema_class)
        self.redis_client = redis.Redis(host='localhost', port=6379)

    @lru_cache(maxsize=100)
    def get_field_description(self, field_name: str) -> str:
        """Cached field description"""
        return super().get_field_description(field_name)
```

### 2. Async Processing

```python
import asyncio
from typing import List

class AsyncFormAgent:
    """Async version của Form Agent"""

    async def process_message_async(self, user_message: str) -> str:
        """Async message processing"""
        # Extract info asynchronously
        extracted = await self.extract_information_async(user_message)

        # Update state
        for field_name, value in extracted.items():
            await self.state_manager.update_field_async(field_name, value)

        return await self.generate_response_async()

    async def extract_information_async(self, text: str) -> Dict:
        """Async extraction"""
        # Use async LLM calls
        pass
```

## 🎓 Best Practices

1. **Luôn validate input từ user**
2. **Log tất cả interactions để debug và improve**
3. **Handle errors gracefully**
4. **Provide clear feedback về progress**
5. **Test với nhiều scenarios khác nhau**
6. **Monitor performance và accuracy**
7. **Regularly update prompts dựa trên feedback**
8. **Implement proper authentication và authorization**
9. **Use environment variables cho sensitive data**
10. **Document code và API thoroughly**

## 🔄 Monitoring và Logging

```python
import logging
from datetime import datetime

class FormAgentLogger:
    """Logger cho Form Agent"""

    def __init__(self):
        self.logger = logging.getLogger("FormAgent")
        self.logger.setLevel(logging.INFO)

    def log_extraction(
        self,
        session_id: str,
        extracted_fields: Dict[str, Any]
    ):
        """Log khi extract được fields"""
        self.logger.info(f"""
        [EXTRACTION] Session: {session_id}
        Timestamp: {datetime.now()}
        Extracted: {extracted_fields}
        """)

    def log_confirmation(self, session_id: str, final_data: Dict[str, Any]):
        """Log khi user confirm"""
        self.logger.info(f"""
        [CONFIRMATION] Session: {session_id}
        Timestamp: {datetime.now()}
        Final Data: {final_data}
        """)

    def log_save(self, session_id: str, submission_id: int):
        """Log khi save thành công"""
        self.logger.info(f"""
        [SAVE] Session: {session_id}
        Submission ID: {submission_id}
        Timestamp: {datetime.now()}
        """)
```

## 📚 Kết luận

FormAgent là một giải pháp mạnh mẽ để thu thập thông tin từ người dùng thông qua cuộc trò chuyện tự nhiên. Hệ thống này:

- ✅ Giảm friction trong việc điền form
- ✅ Tăng user experience
- ✅ Tự động validate và xử lý dữ liệu
- ✅ Linh hoạt với nhiều loại form khác nhau
- ✅ Dễ dàng mở rộng và maintain

## 🚀 Next Steps

1. Implement basic version với một form đơn giản
2. Test với real users và gather feedback
3. Improve prompts dựa trên kết quả
4. Add thêm features như multi-language, clarification, etc.
5. Optimize performance và accuracy
6. Deploy to production

## 📞 Tài liệu tham khảo

- [LangChain Documentation](https://python.langchain.com/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [SQLAlchemy Documentation](https://docs.sqlalchemy.org/)
