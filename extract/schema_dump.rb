require "json"
require "prism"

# db/schema.rb is Ruby: tables are `create_table "name" do |t| t.type "col" end` and
# `add_foreign_key "from", "to"`; reading it with Prism avoids loading Rails.
schema = ARGV[0] or abort("usage: schema_dump.rb <db/schema.rb>")
result = Prism.parse_file(schema)
abort("schema does not parse") unless result.success?

def strings(node)
  return [] unless node.arguments
  node.arguments.arguments.grep(Prism::StringNode).map(&:unescaped)
end

def walk(node, table)
  if node.is_a?(Prism::CallNode)
    case node.name
    when :create_table
      table = strings(node).first
      puts JSON.generate(kind: "table", name: table)
    when :add_foreign_key
      from, to = strings(node)
      puts JSON.generate(kind: "fk", from: from, to: to)
    else
      if table && node.receiver.is_a?(Prism::LocalVariableReadNode) && node.receiver.name == :t
        column = strings(node).first
        puts JSON.generate(kind: "column", table: table, name: column, type: node.name.to_s) if column
      end
    end
  end
  node.compact_child_nodes.each { |child| walk(child, table) }
end

walk(result.value, nil)
