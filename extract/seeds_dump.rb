require "json"
require "prism"

# The permission catalogue lives in db/seeds.rb as the `permission_data` array of hashes
# (subject_class, action, scope, name, description); it is data, not code, so the graph reads
# the literals instead of loading the app.
seeds = ARGV[0] or abort("usage: seeds_dump.rb <db/seeds.rb>")
result = Prism.parse_file(seeds)
abort("seeds do not parse") unless result.success?

def literal(node)
  case node
  when Prism::SymbolNode, Prism::StringNode then node.unescaped
  when Prism::ArrayNode then node.elements.map { |e| literal(e) }
  else node&.slice
  end
end

def walk(node)
  if node.is_a?(Prism::LocalVariableWriteNode) && node.name == :permission_data
    value = node.value
    value = value.receiver if value.is_a?(Prism::CallNode) && value.name == :freeze
    value.elements.grep(Prism::HashNode).each do |hash|
      record = { kind: "permission" }
      hash.elements.each { |pair| record[literal(pair.key)] = literal(pair.value) if pair.respond_to?(:key) }
      puts JSON.generate(record)
    end
  end
  node.compact_child_nodes.each { |child| walk(child) }
end

walk(result.value)
