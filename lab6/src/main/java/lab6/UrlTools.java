package lab6;

import dev.langchain4j.agent.tool.P;
import dev.langchain4j.agent.tool.Tool;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Locale;
import java.util.regex.Pattern;

public class UrlTools {
    private static final Pattern CHARSET = Pattern.compile("charset\\s*=\\s*[\"']?([\\w.-]+)", Pattern.CASE_INSENSITIVE);
    private static final int MAX_CHARS = 6000;
    private static final String RETRY = "Подумай ещё раз хорошенько и попроси ссылку на текстовую страницу.";

    private final HttpClient client = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .followRedirects(HttpClient.Redirect.NORMAL)
            .build();

    @Tool("Download a web page and return its HTML or text")
    public String fetchURL(@P("Full http or https URL of the page") String url) {
        System.out.println("fetchURL: " + url);
        try {
            var request = HttpRequest.newBuilder(URI.create(url))
                    .timeout(Duration.ofSeconds(20))
                    .GET().build();
            var response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
            try (var body = response.body()) {
                int status = response.statusCode();
                String type = response.headers().firstValue("Content-Type").orElse("");
                System.out.println("HTTP " + status + " " + (type.isBlank() ? "без Content-Type" : type));
                if (!type.isBlank() && !isText(type)) {
                    return "Бинарный или неподдерживаемый тип файла (" + type + "). " + RETRY;
                }
                if (status < 200 || status >= 300) return "Не удалось открыть страницу. HTTP " + status;

                byte[] data = body.readNBytes(4 * MAX_CHARS);
                if (type.isBlank() && containsNullByte(data)) {
                    return "Похоже на бинарный файл. " + RETRY;
                }

                var match = CHARSET.matcher(type);
                Charset charset = match.find() ? Charset.forName(match.group(1)) : StandardCharsets.UTF_8;
                String html = new String(data, charset);
                if (html.length() > MAX_CHARS) return html.substring(0, MAX_CHARS) + "\n[Страница сокращена]";
                return html;
            }
        } catch (IOException | IllegalArgumentException e) {
            return "Не удалось загрузить страницу. " + e.getMessage();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return "Загрузка прервана.";
        }
    }

    private boolean containsNullByte(byte[] data) {
        for (byte b : data) {
            if (b == 0) return true;
        }
        return false;
    }

    private boolean isText(String contentType) {
        String mime = contentType.split(";", 2)[0].strip().toLowerCase(Locale.ROOT);
        return mime.startsWith("text/") || mime.endsWith("+xml") || mime.endsWith("+json")
                || mime.equals("application/xml") || mime.equals("application/json")
                || mime.equals("application/javascript");
    }
}
