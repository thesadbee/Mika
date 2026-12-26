package com.wangzan101.mika.core.model

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * `prompt_cache_key` 仅发给 Responses 和官方 OpenAI 端点(`https://api.openai.com`):
 * 自定义/第三方 OpenAI 兼容网关(含探测与正式调用)不发 `prompt_cache_key`,避免严格网关直接回 422 且不点名字段(#1616)。
 */
class PromptCacheKeyTest {
    private lateinit var server: MockWebServer

    @Before fun setUp() { server = MockWebServer().also { it.start() } }
    @After fun tearDown() { server.shutdown() }

    private val caps = Capabilities(true, false, 128000, false)
    private val user = listOf(Message(Role.User, listOf(Part.Text("hi")), Author.User))
    private val tools = listOf(ToolSpec("get_time", "Returns the current time.", """{"type":"object","properties":{}}"""))
    private fun base() = server.url("/v1").toString().trimEnd('/')
    private fun sent(): JsonObject = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
    private fun key(body: JsonObject) = body["prompt_cache_key"]?.jsonPrimitive?.content
    private fun chatOk() = MockResponse().setHeader("Content-Type", "application/json")
        .setBody("""{"choices":[{"message":{"content":"a"}}]}""")
    private fun chatStreamOk() = MockResponse().setHeader("Content-Type", "text/event-stream")
        .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
    private fun responsesOk() = MockResponse().setHeader("Content-Type", "text/event-stream")
        .setBody("""data: {"type":"response.completed","response":{"status":"completed"}}""" + "\n\n")
    private fun rejected(status: Int) = MockResponse().setResponseCode(status)
        .setBody("""{"error":{"message":"Unrecognized request argument: prompt_cache_key","param":"prompt_cache_key"}}""")

    private fun chat(session: ModelSession?, baseUrl: String = base()) =
        OpenAiCompatModel(baseUrl, "sk", "m", caps, OkHttpClient(), promptCacheKey = session?.id)
    private fun responses(session: ModelSession?) =
        ResponsesModel(base(), BearerToken.fixed("k"), "gpt-x", caps, OkHttpClient(), promptCacheKey = session?.id)

    @Test fun customOpenAiCompatGatewayOmitsPromptCacheKeyEvenWhenSessionProvided() = runTest {
        val session = ModelSession.of("conv-a")
        server.enqueue(chatOk())
        chat(session).complete("s", user, tools)
        assertFalse("non-streaming custom gateway must not receive prompt_cache_key", sent().containsKey("prompt_cache_key"))

        server.enqueue(chatStreamOk())
        chat(session).completeStreaming("s", user, tools) {}
        assertFalse("streaming custom gateway must not receive prompt_cache_key", sent().containsKey("prompt_cache_key"))

        // 常见第三方/自定义/非官方 OpenAI 兼容地址一律不写 prompt_cache_key
        for (url in listOf(
            "http://10.212.82.50:3000/v1",
            "https://api.deepseek.com",
            "http://api.openai.com/v1",
            "https://api.openai.com.evil.example/v1",
            "https://api.openai.com:8443/v1",
        )) {
            assertFalse(url, OpenAiCompatModel.isOfficialOpenAiEndpoint(url))
            assertFalse(url, chat(session, baseUrl = url).body("s", user, tools).containsKey("prompt_cache_key"))
        }
    }

    @Test fun strictGatewayRejectingPromptCacheKeyWith422SucceedsOnFirstRequest() = runTest {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val json = Json.parseToJsonElement(request.body.readUtf8()).jsonObject
                if (json.containsKey("prompt_cache_key")) {
                    return MockResponse().setResponseCode(422).setHeader("Content-Type", "application/json")
                        .setBody("""{"error":{"message":"上游返回：字段不受支持或格式错误，请检查请求参数。","param":""}}""")
                }
                return MockResponse().setHeader("Content-Type", "application/json").setBody(
                    """{"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,""" +
                        """"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{}"}}]}}]}""",
                )
            }
        }
        val reply = chat(ModelSession.of("conv-a")).complete("s", user, tools)
        assertEquals(StopReason.ToolUse, reply.stopReason)
        assertTrue(reply.parts.contains(Part.ToolCall("c1", "get_time", "{}")))
        assertEquals(1, server.requestCount)
    }

    @Test fun officialOpenAiCompatEndpointStillSendsPromptCacheKey() {
        val a = ModelSession.of("conv-a")
        val b = ModelSession.of("conv-b")
        assertTrue(OpenAiCompatModel.isOfficialOpenAiEndpoint("https://api.openai.com/v1"))
        assertTrue(OpenAiCompatModel.isOfficialOpenAiEndpoint(" https://api.openai.com/v1/ "))

        val first = chat(a, baseUrl = "https://api.openai.com/v1").body("s", user, tools)
        val second = chat(b, baseUrl = "https://api.openai.com/v1").body("s", user, tools)
        val withoutKey = chat(null, baseUrl = "https://api.openai.com/v1").body("s", user, tools)
        val omitted = chat(a, baseUrl = "https://api.openai.com/v1").body("s", user, tools, omit = setOf("prompt_cache_key"))

        assertEquals(a.id, key(first))
        assertEquals(b.id, key(second))
        assertNotEquals(key(first), key(second))
        assertFalse(withoutKey.containsKey("prompt_cache_key"))
        assertFalse(omitted.containsKey("prompt_cache_key"))
    }

    @Test fun responsesSharesOneKeyAcrossStepsAndDropsWhenRejected() = runTest {
        val a = ModelSession.of("conv-a")
        repeat(2) {
            server.enqueue(responsesOk()); responses(ModelSession.of("conv-a")).complete("s", user, emptyList())
        }
        assertEquals(listOf(a.id, a.id), List(2) { key(sent()) })

        server.enqueue(responsesOk()); responses(ModelSession.of("conv-b")).complete("s", user, emptyList())
        assertNotEquals(a.id, key(sent()))

        server.enqueue(responsesOk()); responses(null).complete("s", user, emptyList())
        assertFalse(sent().containsKey("prompt_cache_key"))

        val r = responses(a)
        server.enqueue(rejected(400)); server.enqueue(responsesOk()); server.enqueue(responsesOk())
        r.complete("s", user, emptyList())
        r.complete("s", user, emptyList())
        assertEquals(a.id, key(sent()))
        assertFalse(sent().containsKey("prompt_cache_key"))
        assertFalse(sent().containsKey("prompt_cache_key"))
    }
}
