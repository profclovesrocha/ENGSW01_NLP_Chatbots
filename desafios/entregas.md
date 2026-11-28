# DAY 1:
- Entrega do Desafio · Bloco 2
  
# DAY 2:
- PROJETO COM TInject: https://github.com/mikelustosa/Projeto-TInject
- Chat App: https://github.com/profclovesrocha/ideias/blob/main/Projects/3-Advanced/Chat-App.md

# Decrição do Projeto Final 
- https://docs.google.com/document/d/1K7WT_gnaNdgtZoU7S8sB42QWa-5Llcnqdo5AJg5UGL0/edit?usp=sharing 

# Projeto Final 
🏗️ Arquitetura da Solução Integrada
  [ Cockpit / EFB iPad ]                  [ Operações Hangar / ATC ]
Comandante Gabriel Medeiros                Controladores de Tráfego
            │                                         │
            ▼                                         ▼
┌───────────────────────┐                 ┌───────────────────────┐
│   FASTAPI SERVICE     │                 │   FLASK ADMIN DASH    │
│  (/api/v1/chat/talk)  │                 │   (/admin/dashboard)  │
│  - Validação Pydantic │                 │  - Monitor de Handoff │
│  - Janela Deslizante  │                 │  - Tabela de Sessões  │
└───────────┬───────────┘                 └───────────┬───────────┘
            │                                         │
            └─────────────────┬───────────────────────┘
                              ▼
                ┌───────────────────────────┐
                │   BANCO DE DADOS MYSQL    │
                │  (Pilotos, REH, Sessões)  │
                └───────────────────────────┘
🔑 Componentes Principais do Código
1. Mapeamento de Tabelas MySQL (SQLAlchemy ORM)
O banco de dados relacional armazena os dados cadastrais do piloto, os corredores REH oficiais e o histórico de mensagens:
class PilotModel(Base):
    __tablename__ = "pilots"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    license_number = Column(String(50), unique=True)
    total_hours = Column(Integer, default=4200)
    aircraft_model = Column(String(50), default="AgustaWestland AW109")

class REHRouteModel(Base):
    __tablename__ = "reh_routes"
    id = Column(Integer, primary_key=True)
    corridor_code = Column(String(20), unique=True) # Ex: REH_BRAVO
    altitude_min_ft = Column(Integer, nullable=False)
    altitude_max_ft = Column(Integer, nullable=False)
    mandatory_reporting_points = Column(Text, nullable=False) # JSON
    weather_minima_vfr = Column(String(200), nullable=False)

class ChatSessionModel(Base):
    __tablename__ = "chat_sessions"
    id = Column(Integer, primary_key=True)
    pilot_id = Column(Integer, ForeignKey("pilots.id"))
    consecutive_fallbacks = Column(Integer, default=0)
    handoff_active = Column(Boolean, default=False)
    handoff_reason = Column(String(255), nullable=True)
2. Validação Estrita de Saída com Pydantic V2
Garante resposta JSON estruturada sem alucinações aeronáuticas:
class BotResponseSchema(BaseModel):
    reply: str = Field(..., description="Resposta ultra-concisa para o cockpit.")
    intent: str = Field(..., description="Intenção detectada.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    corredor_reh: Optional[str] = Field(None)
    altitude_autorizada_ft: Optional[int] = Field(None)
    pontos_notificacao: List[str] = Field(default_factory=list)
    restricoes_meteorologicas: Optional[str] = Field(None)
    fallback_level: int = Field(0, ge=0, le=3)
    requires_handoff: bool = Field(False)
    handoff_reason: Optional[str] = Field(None)
3. Endpoint FastAPI (POST /api/v1/chat/talk)
Serviço assíncrono para atendimento rápido no cockpit com gestão de contexto por Janela Deslizante:
@fastapi_app.post("/api/v1/chat/talk", response_model=BotResponseSchema)
def chat_talk(payload: ChatInputSchema, db: Session = Depends(get_db)):
    pilot = db.query(PilotModel).filter_by(id=payload.pilot_id).first()
    session = db.query(ChatSessionModel).filter_by(id=payload.session_id).first()

    if session.handoff_active:
        raise HTTPException(status_code=400, detail="Sessão sob controle do ATC (Handoff Ativo).")

    # Registra mensagem no MySQL e executa motor NLP
    user_msg = ChatMessageModel(session_id=session.id, role="user", content=payload.message)
    db.add(user_msg)
    
    bot_output = execute_reh_nlp_engine(payload.message, session, db)

    # Persiste resposta tipada no MySQL
    bot_msg = ChatMessageModel(
        session_id=session.id,
        role="assistant",
        content=bot_output.reply,
        raw_json=bot_output.model_dump_json()
    )
    db.add(bot_msg)
    db.commit()
    return bot_output
4. Dashboard Web em Flask (/admin/dashboard)
Interface para operadores de hangar e controladores de tráfego monitorarem chamados com Handoff ativado:
@flask_app.route("/admin/dashboard")
def admin_dashboard():
    db = SessionLocal()
    sessions = db.query(ChatSessionModel).all()
    # Renders HTML Table listando pilotos, falhas e alertas de Handoff em tempo real
    return render_template_string(HTML_DASHBOARD_TEMPLATE, sessions=sessions)
🧪 Como Testar e Executar
Configurar variáveis do MySQL (opcional):
export DATABASE_URL="mysql+pymysql://usuario:senha@localhost:3306/reh_db"
(Caso não configure, o script utiliza SQLite como banco de teste automático).
Executar o script backend:
python3 techbot_reh_backend.py
Subir a API FastAPI com Uvicorn:
uvicorn techbot_reh_backend:fastapi_app --reload --port 8000
Subir o Dashboard Flask:
flask --app techbot_reh_backend:flask_app run --port 5000
